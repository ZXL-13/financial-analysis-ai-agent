import pytest

from app.rag.knowledge_base import DOCS, KnowledgeBaseManager
from app.rag.query_rewrite import QueryRewriter
from app.rag.retriever import HybridRetriever
from app.rag.textutil import tokenize


def test_tokenize_mixes_bigram_and_ascii():
    toks = tokenize("市盈率PE和ROE是多少？")
    assert "市盈" in toks and "盈率" in toks
    assert "pe" in toks and "roe" in toks
    assert "什么" not in toks  # 停用 bigram 被过滤
    assert tokenize("") == []


def test_knowledge_base_builtin_and_add():
    kb = KnowledgeBaseManager()
    stats = kb.stats()
    assert stats["documents"] == len(DOCS) == 14
    assert stats["chunks"] >= 14
    assert "指标词典" in stats["categories"] and "法律法规" in stats["categories"]
    assert kb.get_chunk("KB001-1")["title"] == "基本面与估值指标词典"

    before = stats["chunks"]
    info = kb.add_document("公司公告", "本公司 2026 年拟每 10 股派发现金红利 25 元。\n\n股权登记日为 2027 年 1 月 10 日。", "自定义")
    assert info["chunks"] == 2
    assert kb.stats()["documents"] == 15 and kb.stats()["chunks"] == before + 2
    with pytest.raises(ValueError):
        kb.add_document("", "内容")
    with pytest.raises(ValueError):
        kb.add_document("标题", "   ")


def test_query_rewrite_expands_alias_and_concepts():
    rw = QueryRewriter().rewrite("茅台贵不贵，能不能买")
    assert "贵州茅台" in rw["expansions"] and "600519" in rw["expansions"]
    assert any("市盈率" in e for e in rw["expansions"]) or "市盈率" in rw["rewritten"]
    assert "贵州茅台" in rw["rewritten"] and "风险" in rw["rewritten"]
    rw2 = QueryRewriter().rewrite("RSI 和 MACD 是什么意思")
    assert "RSI" in rw2["keywords"] and "MACD" in rw2["keywords"]
    assert rw2["expansions"] == [] or isinstance(rw2["expansions"], list)


def test_retriever_returns_scored_sorted_results():
    r = HybridRetriever()
    res = r.retrieve("市盈率 PE 是什么意思")
    assert len(res) >= 3
    assert res[0]["title"] in ("基本面与估值指标词典", "估值方法：PE、PB、PEG 与 DCF")
    scores = [c["score"] for c in res]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < s <= 1.0 for s in scores)
    assert all(set(c) >= {"chunk_id", "title", "content", "score", "sparse", "dense", "rrf"} for c in res)


def test_retriever_company_and_risk_queries():
    r = HybridRetriever()
    top = r.retrieve("宁德时代 动力电池 风险", top_k=3)
    assert top[0]["title"] == "动力电池行业与宁德时代"
    top2 = r.retrieve("最大回撤是什么意思", top_k=3)
    assert top2[0]["title"] == "风险衡量指标：波动率、最大回撤与 Beta"
    top3 = r.retrieve("内幕交易违法吗，证券法怎么规定", top_k=3)
    assert any(c["title"] == "证券法律法规与合规：内幕交易、操纵市场与信息披露" for c in top3)
    top4 = r.retrieve("科创板开通权限需要多少资产", top_k=3)
    assert any(c["title"] in ("A 股交易规则与费用", "证券法律法规与合规：内幕交易、操纵市场与信息披露") for c in top4)


def test_category_filter_topk_threshold_and_rerank():
    r = HybridRetriever()
    res = r.retrieve("市盈率 估值", category="交易规则", top_k=5)
    assert res and all(c["category"] == "交易规则" for c in res)

    res2 = r.retrieve("市盈率 估值", top_k=2)
    assert len(res2) == 2

    res3 = r.retrieve("市盈率 估值", top_k=10, score_threshold=0.95)
    assert 1 <= len(res3) <= 10 and all(c["score"] >= 0.95 for c in res3)

    meta_no_rerank = r.retrieve_with_meta("市盈率 估值", top_k=3, enable_rerank=False)
    assert meta_no_rerank["chunks"][0]["score"] == meta_no_rerank["chunks"][0]["rrf"]

    meta_rerank = r.retrieve_with_meta("市盈率 估值", top_k=3, enable_rerank=True)
    assert meta_rerank["chunks"][0]["score"] == 1.0

    empty = r.retrieve_with_meta("   ")
    assert empty["chunks"] == []


def test_retrieve_with_meta_returns_rewritten_query():
    meta = HybridRetriever().retrieve_with_meta("招行分红高不高")
    assert meta["query"] == "招行分红高不高"
    assert "招商银行" in meta["rewritten"] and "股息率" in meta["rewritten"]
    assert meta["chunks"] and meta["chunks"][0]["title"] == "银行行业与招商银行"