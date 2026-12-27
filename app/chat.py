"""会话服务：把编排器、知识库、LLMOps、SQLite 串起来（FastAPI 和 Streamlit 共用）。"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path

from .agents.orchestrator import AGENT_ORDER, Orchestrator, StockNotFoundError
from .config import Settings
from .dataops.pipeline import DataPipeline, ensure_data, load_history, load_latest, load_summary
from .dataops.stocks import STOCKS
from .llm import LLMClient
from .llmops.monitor import LLMOpsMonitor
from .rag.knowledge_base import KnowledgeBaseManager
from .rag.retriever import HybridRetriever

DDL = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    title TEXT DEFAULT '',
    message_count INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    agent_type TEXT DEFAULT '',
    sources TEXT DEFAULT '[]',
    tokens INTEGER DEFAULT 0,
    latency_ms REAL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT DEFAULT '',
    stock_code TEXT DEFAULT '',
    stock_name TEXT DEFAULT '',
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class ChatService:
    def __init__(self, db_path: str | Path | None = None, llm: LLMClient | None = None, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.db_path = str(db_path or self.settings.db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(DDL)
        self.conn.commit()

        self.llm = llm or LLMClient(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
            model=self.settings.llm_model,
            timeout=self.settings.llm_timeout,
        )
        self.monitor = LLMOpsMonitor(self.db_path)
        self.kb = KnowledgeBaseManager()
        self.retriever = HybridRetriever(self.kb)
        ensure_data(self.db_path)
        self.orchestrator = Orchestrator(self.db_path, llm=self.llm, monitor=self.monitor, retriever=self.retriever)

    def close(self) -> None:
        self.conn.close()
        self.monitor.close()

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _now() -> str:
        return datetime.now().isoformat(timespec="seconds")

    def _get_session(self, session_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------ chat
    def chat(self, message: str, session_id: str | None = None, agent_type: str | None = None, enable_rag: bool = True) -> dict:
        message = (message or "").strip()
        if not message:
            raise ValueError("消息不能为空")
        if agent_type is not None and agent_type not in AGENT_ORDER:
            raise ValueError(f"未知的 agent 类型：{agent_type}，可选：{AGENT_ORDER}")

        session_id = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:10]}"
        session_created = self._get_session(session_id) is None

        t0 = time.perf_counter()
        # 先执行再落库：问题无法识别（如没有股票标的）时抛错，不留下空会话
        result = self.orchestrator.run(
            query=message,
            session_id=session_id,
            agent_types=[agent_type] if agent_type else None,
            enable_rag=enable_rag,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        now = self._now()
        agents = result["agents"]
        primary = agents[-1]["agent"] if agents else "researcher"
        sources = result["sources"] if enable_rag else []
        stock = result["stock"] or {}

        if session_created:
            self.conn.execute(
                "INSERT INTO chat_sessions(id, title, message_count, created_at, updated_at) VALUES (?, ?, 2, ?, ?)",
                (session_id, message[:28], now, now),
            )
        else:
            self.conn.execute(
                "UPDATE chat_sessions SET message_count = message_count + 2, updated_at = ? WHERE id = ?",
                (now, session_id),
            )

        # 报告归档
        report_id = None
        if any(a["agent"] == "report" for a in agents):
            cur = self.conn.execute(
                "INSERT INTO reports(session_id, stock_code, stock_name, title, content, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, stock.get("code", ""), stock.get("name", ""), agents[-1]["data"].get("title", "投研报告"), result["final_response"], now),
            )
            report_id = cur.lastrowid

        # 消息落库
        self.conn.execute(
            "INSERT INTO chat_messages(session_id, role, content, agent_type, sources, tokens, latency_ms, created_at) VALUES (?, 'user', ?, '', '[]', 0, 0, ?)",
            (session_id, message, now),
        )
        self.conn.execute(
            "INSERT INTO chat_messages(session_id, role, content, agent_type, sources, tokens, latency_ms, created_at) VALUES (?, 'assistant', ?, ?, ?, ?, ?, ?)",
            (session_id, result["final_response"], primary, json.dumps(sources, ensure_ascii=False), result["tokens"], latency_ms, now),
        )
        self.conn.commit()

        return {
            "session_id": session_id,
            "session_created": session_created,
            "message": result["final_response"],
            "agent_type": primary,
            "intent": result["intent"],
            "stock": result["stock"],
            "agents": [
                {
                    "agent": a["agent"],
                    "name": a["name"],
                    "title": a["title"],
                    "steps": a["steps"],
                    "tokens": a["tokens"],
                    "latency_ms": a["latency_ms"],
                    "provider": a["provider"],
                    "confidence": a["confidence"],
                }
                for a in agents
            ],
            "sources": sources,
            "token_usage": {"total": result["tokens"]},
            "latency_ms": latency_ms,
            "trace": result["trace"],
            "report_id": report_id,
            "created_at": self._now(),
        }

    # ------------------------------------------------------------ sessions / reports
    def list_sessions(self, limit: int = 20) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM chat_sessions ORDER BY updated_at DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def history(self, session_id: str) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id", (session_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["sources"] = json.loads(d["sources"] or "[]")
            except json.JSONDecodeError:
                d["sources"] = []
            out.append(d)
        return out

    def list_reports(self, limit: int = 20) -> list[dict]:
        rows = self.conn.execute(
            "SELECT id, session_id, stock_code, stock_name, title, created_at, length(content) AS length FROM reports ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_report(self, report_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------ RAG
    def rag_query(self, query: str, top_k: int = 5, category: str | None = None, score_threshold: float = 0.0) -> dict:
        return self.retriever.retrieve_with_meta(query, top_k=top_k, category=category, score_threshold=score_threshold)

    def add_knowledge(self, title: str, content: str, category: str = "自定义") -> dict:
        info = self.kb.add_document(title, content, category)
        self.retriever = HybridRetriever(self.kb)
        self.orchestrator.retriever = self.retriever
        return info

    def kb_stats(self) -> dict:
        return self.kb.stats()

    # ------------------------------------------------------------ data
    def stock_detail(self, code: str, bars: int = 120) -> dict | None:
        code = (code or "").strip()
        if code not in STOCKS:
            return None
        meta = STOCKS[code]
        snap = load_summary(self.db_path, code)
        history = load_history(self.db_path, code)[-bars:]
        return {
            "code": code,
            "name": meta["name"],
            "industry": meta["industry"],
            "sector": meta["sector"],
            "market_cap": meta["market_cap"],
            "pe_ttm": meta["pe_ttm"],
            "pb": meta["pb"],
            "roe": meta["roe"],
            "revenue_growth": meta["revenue_growth"],
            "profit_growth": meta["profit_growth"],
            "gross_margin": meta["gross_margin"],
            "debt_ratio": meta["debt_ratio"],
            "dividend_yield": meta["dividend_yield"],
            "snapshot": snap,
            "latest": load_latest(self.db_path, code),
            "history": history,
            "disclaimer": "内置样例数据，不构成投资建议",
        }

    def list_stocks(self) -> list[dict]:
        from .dataops.stocks import list_stocks

        out = []
        for s in list_stocks():
            snap = load_summary(self.db_path, s["code"])
            out.append({**s, "pct_chg": snap.get("pct_chg", 0.0), "rsi14": snap.get("rsi14"), "ma20": snap.get("ma20"), "ma60": snap.get("ma60")})
        return out

    def run_pipeline(self) -> dict:
        pipe = DataPipeline(self.db_path)
        try:
            return pipe.run()
        finally:
            pipe.close()

    def pipeline_runs(self, limit: int = 10) -> list[dict]:
        pipe = DataPipeline(self.db_path)
        try:
            return pipe.runs(limit)
        finally:
            pipe.close()

    # ------------------------------------------------------------ llmops
    def llmops_metrics(self) -> dict:
        return self.monitor.metrics()

    def llmops_recent(self, limit: int = 20) -> list[dict]:
        return self.monitor.recent(limit)

    def llmops_daily(self, days: int = 7) -> list[dict]:
        return self.monitor.daily(days)


__all__ = ["ChatService", "StockNotFoundError"]