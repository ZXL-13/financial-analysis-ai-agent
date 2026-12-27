"""Agent 基类：统一的结果结构与 LLM 调用/监控钩子。"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from ..llm import LLMClient
from ..llmops.monitor import LLMOpsMonitor
from ..rag.retriever import HybridRetriever


@dataclass
class AgentResult:
    agent: str
    name: str
    title: str
    content: str
    data: dict = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    tokens: int = 0
    latency_ms: float = 0.0
    provider: str = "offline-template"
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class BaseAgent:
    agent_type: str = ""
    name: str = ""
    description: str = ""

    def __init__(self, llm: LLMClient | None = None, monitor: LLMOpsMonitor | None = None, retriever: HybridRetriever | None = None):
        self.llm = llm or LLMClient()
        self.monitor = monitor
        self.retriever = retriever

    # ------------------------------------------------------------ LLM
    def _llm(self, system: str, prompt: str, fallback: str, session_id: str = "") -> tuple[str, int, str, float, bool]:
        """调用 LLM 润色并记录 LLMOps，返回 (text, tokens, provider, latency_ms, success)。"""
        t0 = time.perf_counter()
        res = self.llm.polish(system, prompt, fallback)
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        tokens = res.total_tokens
        if self.monitor is not None:
            model = res.provider.split(":", 1)[-1] if res.provider.startswith("openai-compatible:") else res.provider
            self.monitor.log_call(
                model=model,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                latency_ms=max(res.latency_ms, elapsed),
                success=res.success,
                agent=self.agent_type,
                session_id=session_id,
                prompt_preview=prompt,
            )
            if res.error:
                res.error = res.error
        return res.text, tokens, res.provider, max(res.latency_ms, elapsed), res.success

    def run(self, ctx: dict) -> AgentResult:  # pragma: no cover - 抽象方法
        raise NotImplementedError


# ---------------------------------------------------------------- formatting helpers
def pct(x: float | None, digits: int = 1, signed: bool = False) -> str:
    if x is None:
        return "—"
    val = x * 100
    return f"{val:+.{digits}f}%" if signed else f"{val:.{digits}f}%"


def num(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x:,.{digits}f}"