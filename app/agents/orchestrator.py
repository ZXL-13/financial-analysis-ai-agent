"""多 Agent 编排器：识别标的与意图 → 按依赖顺序调度 → 汇总最终回答与执行轨迹。"""

from __future__ import annotations

import time
from datetime import datetime

from ..dataops.pipeline import ensure_data, load_summary
from ..dataops.stocks import STOCKS, find_stock, list_stocks
from ..llm import LLMClient
from ..llmops.monitor import LLMOpsMonitor
from ..rag.retriever import HybridRetriever
from .base import AgentResult, BaseAgent
from .report_agent import ReportAgent
from .researcher import ResearchAgent
from .risk_agent import RiskAgent
from .strategist import StrategistAgent

AGENT_CLASSES: dict[str, type[BaseAgent]] = {
    "researcher": ResearchAgent,
    "risk": RiskAgent,
    "strategist": StrategistAgent,
    "report": ReportAgent,
}
AGENT_ORDER = ["researcher", "risk", "strategist", "report"]

FULL_CUES = ("研报", "报告", "全面", "详细分析", "深度分析", "综合分析", "完整分析")
RISK_CUES = ("风险", "风控", "波动", "回撤", "稳不稳", "安全吗", "危险", "风险大")
STRATEGY_CUES = ("策略", "建议", "仓位", "能不能买", "能买吗", "可以买吗", "值得买", "要不要买", "该买", "买点", "卖点", "止损", "止盈", "建仓", "加仓", "减仓", "操作")
RESEARCH_CUES = ("估值", "财报", "基本面", "市盈率", "pe", "pb", "roe", "毛利", "营收", "净利润", "分红", "股息", "怎么样", "好不好", "分析", "贵不贵", "便宜")
CATALOG_CUES = ("哪些股票", "股票池", "支持哪些", "支持的股票", "可以分析哪些", "能分析哪些", "股票列表")

DISCLAIMER = "*免责声明：以上内容基于内置样例行情与规则模板生成，仅供学习交流，不构成投资建议。市场有风险，投资需谨慎。*"


class StockNotFoundError(ValueError):
    def __init__(self, query: str):
        self.query = query
        self.supported = list_stocks()
        names = "、".join(f"{s['name']}（{s['code']}）" for s in self.supported)
        super().__init__(f"没有从问题中识别到股票标的。当前支持：{names}")


class Orchestrator:
    def __init__(
        self,
        db_path: str,
        llm: LLMClient | None = None,
        monitor: LLMOpsMonitor | None = None,
        retriever: HybridRetriever | None = None,
    ):
        self.db_path = db_path
        self.llm = llm or LLMClient()
        self.monitor = monitor
        self.retriever = retriever or HybridRetriever()
        ensure_data(db_path)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def resolve_stock(query: str) -> dict | None:
        low = (query or "").lower()
        hits: list[tuple[int, dict]] = []
        for meta in STOCKS.values():
            keys = [meta["code"], meta["name"], *meta["aliases"]]
            for k in keys:
                pos = low.find(k.lower())
                if pos >= 0:
                    hits.append((pos, meta))
        if not hits:
            return None
        hits.sort(key=lambda x: x[0])
        return hits[0][1]

    @staticmethod
    def detect_intent(query: str) -> tuple[str, list[str]]:
        low = (query or "").lower()
        if any(c in low for c in FULL_CUES):
            return "full_report", ["researcher", "risk", "strategist", "report"]
        if any(c in low for c in STRATEGY_CUES):
            return "strategy", ["researcher", "risk", "strategist"]
        if any(c in low for c in RISK_CUES):
            return "risk", ["risk"]
        if any(c in low for c in RESEARCH_CUES):
            return "research", ["researcher"]
        return "research", ["researcher", "risk"]

    @staticmethod
    def _normalize_chain(agent_types: list[str] | None) -> list[str]:
        if not agent_types:
            return []
        unknown = [a for a in agent_types if a not in AGENT_CLASSES]
        if unknown:
            raise ValueError(f"未知的 agent 类型：{unknown}，可选：{AGENT_ORDER}")
        wanted = set(agent_types)
        if "report" in wanted:
            return ["researcher", "risk", "strategist", "report"]
        return [a for a in AGENT_ORDER if a in wanted]

    def _catalog_reply(self) -> dict:
        rows = "\n".join(
            f"| {s['code']} | {s['name']} | {s['industry']}·{s['sector']} | {s['price']:.2f} | {s['pe_ttm']:.1f} |" for s in list_stocks()
        )
        text = (
            "目前内置 6 只示例标的（行情为本地生成的历史样例数据）：\n\n"
            "| 代码 | 名称 | 行业 | 参考价（元） | PE(TTM) |\n|---|---|---|---|---|\n"
            f"{rows}\n\n"
            "可以这样问我：「帮我出一份贵州茅台的研报」「宁德时代风险大不大」「招商银行现在能不能买」「中芯国际估值贵不贵」。\n\n"
            f"{DISCLAIMER}"
        )
        return {
            "query": "",
            "stock": None,
            "intent": "catalog",
            "agents": [],
            "final_response": text,
            "sources": [],
            "tokens": 0,
            "latency_ms": 0.0,
            "trace": [{"step": 1, "actor": "orchestrator", "action": "返回股票池目录", "detail": "6 只示例标的"}],
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

    # ------------------------------------------------------------ run
    def run(
        self,
        query: str,
        session_id: str = "",
        agent_types: list[str] | None = None,
        enable_rag: bool = True,
    ) -> dict:
        query = (query or "").strip()
        if not query:
            raise ValueError("问题不能为空")
        t0 = time.perf_counter()

        meta = self.resolve_stock(query)
        if meta is None:
            if any(c in query for c in CATALOG_CUES):
                return self._catalog_reply()
            raise StockNotFoundError(query)

        if agent_types:
            chain = self._normalize_chain(agent_types)
            intent = "full_report" if "report" in chain else "custom"
        else:
            intent, chain = self.detect_intent(query)

        snap = load_summary(self.db_path, meta["code"])
        trace: list[dict] = [
            {"step": 1, "actor": "orchestrator", "action": "识别标的", "detail": f"{meta['code']} {meta['name']}"},
            {"step": 2, "actor": "orchestrator", "action": "意图识别", "detail": f"{intent} → " + " → ".join(chain)},
        ]
        ctx: dict = {
            "query": query,
            "stock": meta,
            "snapshot": snap,
            "session_id": session_id,
            "intent": intent,
            "enable_rag": enable_rag,
        }
        results: list[AgentResult] = []
        for agent_type in chain:
            cls = AGENT_CLASSES[agent_type]
            agent = cls(llm=self.llm, monitor=self.monitor, retriever=self.retriever)
            res = agent.run(ctx)
            ctx[agent_type] = res
            results.append(res)
            trace.append(
                {
                    "step": len(trace) + 1,
                    "actor": agent_type,
                    "action": res.title,
                    "detail": "；".join(res.steps[:3]),
                }
            )

        by_type = {r.agent: r for r in results}
        if "report" in by_type:
            final_response = by_type["report"].content
        else:
            header = f"### 📌 {meta['name']}（{meta['code']}）｜收盘 {snap['close']:.2f} 元（{snap['pct_chg']:+.2f}%）\n"
            body = "\n\n---\n\n".join(r.content for r in results)
            final_response = f"{header}\n{body}\n\n---\n{DISCLAIMER}"

        sources: list[dict] = []
        seen: set[str] = set()
        for r in results:
            for s in r.sources:
                key = s.get("chunk_id") or s.get("title", "")
                if key not in seen:
                    seen.add(key)
                    sources.append(s)

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "query": query,
            "stock": {"code": meta["code"], "name": meta["name"], "industry": meta["industry"], "sector": meta["sector"]},
            "intent": intent,
            "agents": [r.to_dict() for r in results],
            "final_response": final_response,
            "sources": sources,
            "tokens": sum(r.tokens for r in results),
            "latency_ms": latency_ms,
            "trace": trace,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

    @staticmethod
    def agent_types() -> list[dict]:
        return [
            {"type": t, "name": AGENT_CLASSES[t].name, "description": AGENT_CLASSES[t].description}
            for t in AGENT_ORDER
        ]