"""混合检索器：BM25 稀疏检索 + 词袋哈希“向量”余弦相似度（近似 Dense）+ RRF 融合 + 规则重排。

为什么用哈希向量近似 Dense：不引入 embedding 模型/向量库，但保留
「稀疏看关键词匹配、稠密看词分布相似、RRF 融合两路排名、rerank 再精排」的完整链路，
接口与真实向量库保持一致，换 Chroma/BGE 时只需替换 `_dense_scores`。
"""

from __future__ import annotations

import math
from collections import Counter

from .knowledge_base import KnowledgeBaseManager
from .query_rewrite import QueryRewriter
from .textutil import tokenize

RRF_K = 60


class HybridRetriever:
    def __init__(self, kb: KnowledgeBaseManager | None = None, dim: int = 512):
        self.kb = kb or KnowledgeBaseManager()
        self.rewriter = QueryRewriter()
        self.dim = dim
        self._build_index()

    # ------------------------------------------------------------ index
    def _build_index(self) -> None:
        self._chunk_tokens: dict[str, Counter] = {}
        self._chunk_vecs: dict[str, dict[int, float]] = {}
        self._chunk_text: dict[str, str] = {}
        df: Counter = Counter()
        for c in self.kb.chunks:
            toks = tokenize(c["title"] + " " + c["title"] + " " + c["content"])
            tf = Counter(toks)
            self._chunk_tokens[c["chunk_id"]] = tf
            self._chunk_vecs[c["chunk_id"]] = self._vectorize(toks)
            self._chunk_text[c["chunk_id"]] = (c["title"] + " " + c["content"]).lower()
            for t in tf:
                df[t] += 1
        self._df = df
        self._n = max(1, len(self.kb.chunks))
        self._avgdl = sum(sum(tf.values()) for tf in self._chunk_tokens.values()) / self._n

    def _vectorize(self, tokens: list[str]) -> dict[int, float]:
        vec: dict[int, float] = {}
        for t in tokens:
            idx = hash_token(t, self.dim)
            vec[idx] = vec.get(idx, 0.0) + 1.0
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    # ------------------------------------------------------------ scoring
    def _sparse_scores(self, q_tokens: list[str]) -> dict[str, float]:
        k1, b = 1.5, 0.75
        scores: dict[str, float] = {}
        for cid, tf in self._chunk_tokens.items():
            dl = sum(tf.values()) or 1
            s = 0.0
            for t in q_tokens:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                idf = math.log(1 + (self._n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self._avgdl))
            scores[cid] = s
        return scores

    def _dense_scores(self, q_tokens: list[str]) -> dict[str, float]:
        qvec = self._vectorize(q_tokens)
        out: dict[str, float] = {}
        for cid, cvec in self._chunk_vecs.items():
            small, big = (qvec, cvec) if len(qvec) < len(cvec) else (cvec, qvec)
            out[cid] = sum(v * big.get(k, 0.0) for k, v in small.items())
        return out

    # ------------------------------------------------------------ public
    def retrieve_with_meta(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
        category: str | None = None,
        enable_rerank: bool = True,
    ) -> dict:
        rewrite = self.rewriter.rewrite(query)
        q_tokens = tokenize(rewrite["rewritten"])
        candidates = [c for c in self.kb.chunks if not category or c["category"] == category]
        if not candidates or not q_tokens:
            return {"query": query, "rewritten": rewrite["rewritten"], "keywords": rewrite["keywords"], "chunks": []}

        cand_ids = {c["chunk_id"] for c in candidates}
        sparse = self._sparse_scores(q_tokens)
        dense = self._dense_scores(q_tokens)

        max_s = max((sparse[i] for i in cand_ids), default=0.0) or 1.0
        max_d = max((dense[i] for i in cand_ids), default=0.0) or 1.0
        sp_norm = {i: sparse[i] / max_s for i in cand_ids}
        de_norm = {i: dense[i] / max_d for i in cand_ids}

        # RRF 融合两路排名
        sp_rank = {cid: r for r, cid in enumerate(sorted(cand_ids, key=lambda i: sp_norm[i], reverse=True), start=1)}
        de_rank = {cid: r for r, cid in enumerate(sorted(cand_ids, key=lambda i: de_norm[i], reverse=True), start=1)}
        rrf = {i: 1 / (RRF_K + sp_rank[i]) + 1 / (RRF_K + de_rank[i]) for i in cand_ids}
        max_rrf = max(rrf.values()) or 1.0

        q_uniq = set(q_tokens)
        final: dict[str, float] = {}
        for cid in cand_ids:
            if enable_rerank:
                text = self._chunk_text[cid]
                coverage = sum(1 for t in q_uniq if t in text) / len(q_uniq)
                # 重排：稀疏 0.55 + 稠密 0.30 + 查询词覆盖率 0.15
                final[cid] = 0.55 * sp_norm[cid] + 0.30 * de_norm[cid] + 0.15 * coverage
            else:
                final[cid] = rrf[cid] / max_rrf
        max_final = max(final.values()) or 1.0

        chunk_map = {c["chunk_id"]: c for c in candidates}
        ranked = sorted(cand_ids, key=lambda i: final[i], reverse=True)
        results: list[dict] = []
        for cid in ranked:
            score = round(final[cid] / max_final, 4)
            if score < score_threshold:
                continue
            c = chunk_map[cid]
            results.append(
                {
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "title": c["title"],
                    "category": c["category"],
                    "content": c["content"],
                    "source": c["source"],
                    "score": score,
                    "sparse": round(sp_norm[cid], 4),
                    "dense": round(de_norm[cid], 4),
                    "rrf": round(rrf[cid] / max_rrf, 4),
                }
            )
            if len(results) >= top_k:
                break
        return {
            "query": query,
            "rewritten": rewrite["rewritten"],
            "keywords": rewrite["keywords"],
            "chunks": results,
        }

    def retrieve(self, query: str, **kwargs) -> list[dict]:
        return self.retrieve_with_meta(query, **kwargs)["chunks"]


def hash_token(token: str, dim: int) -> int:
    """确定性哈希（不依赖 Python 的随机 hash 种子）。"""
    h = 2166136261
    for ch in token:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h % dim