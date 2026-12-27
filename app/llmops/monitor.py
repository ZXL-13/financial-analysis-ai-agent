"""LLMOps 监控：记录每次模型调用的 tokens、耗时、成本、成功率，并做聚合统计。"""

from __future__ import annotations

import sqlite3
import uuid
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

DDL = """
CREATE TABLE IF NOT EXISTS llm_calls (
    call_id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    agent TEXT DEFAULT '',
    session_id TEXT DEFAULT '',
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    total_tokens INTEGER DEFAULT 0,
    latency_ms REAL DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    success INTEGER DEFAULT 1,
    prompt_preview TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
"""

# 每 1K tokens 的美元价格（参考定价，实际计费以厂商账单为准）
PRICE_PER_1K: dict[str, tuple[float, float]] = {
    "deepseek-chat": (0.00027, 0.0011),
    "deepseek-reasoner": (0.00055, 0.0022),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    if model in ("offline-template", "offline-fallback") or model.startswith("offline"):
        return 0.0
    in_price, out_price = PRICE_PER_1K.get(model, PRICE_PER_1K["deepseek-chat"])
    return round(prompt_tokens / 1000 * in_price + completion_tokens / 1000 * out_price, 6)


class LLMOpsMonitor:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(DDL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------ write
    def log_call(
        self,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: float = 0.0,
        cost_usd: float | None = None,
        success: bool = True,
        agent: str = "",
        session_id: str = "",
        prompt_preview: str = "",
    ) -> dict:
        total = int(prompt_tokens) + int(completion_tokens)
        if cost_usd is None:
            cost_usd = estimate_cost(model, prompt_tokens, completion_tokens)
        record = {
            "call_id": f"call_{uuid.uuid4().hex[:12]}",
            "model": model,
            "agent": agent,
            "session_id": session_id,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": total,
            "latency_ms": round(float(latency_ms), 2),
            "cost_usd": round(float(cost_usd), 6),
            "success": 1 if success else 0,
            "prompt_preview": (prompt_preview or "")[:120],
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.conn.execute(
            """INSERT INTO llm_calls(call_id, model, agent, session_id, prompt_tokens, completion_tokens,
                   total_tokens, latency_ms, cost_usd, success, prompt_preview, created_at)
               VALUES (:call_id, :model, :agent, :session_id, :prompt_tokens, :completion_tokens,
                   :total_tokens, :latency_ms, :cost_usd, :success, :prompt_preview, :created_at)""",
            record,
        )
        self.conn.commit()
        record["success"] = bool(record["success"])
        return record

    # ------------------------------------------------------------ read
    @staticmethod
    def _aggregate(rows: list[sqlite3.Row]) -> dict:
        calls = len(rows)
        success_calls = sum(1 for r in rows if r["success"])
        total_tokens = sum(r["total_tokens"] for r in rows)
        latency = sum(r["latency_ms"] for r in rows)
        return {
            "calls": calls,
            "success_calls": success_calls,
            "failed_calls": calls - success_calls,
            "success_rate": round(success_calls / calls, 4) if calls else 0.0,
            "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "completion_tokens": sum(r["completion_tokens"] for r in rows),
            "total_tokens": total_tokens,
            "avg_tokens": round(total_tokens / calls, 1) if calls else 0.0,
            "avg_latency_ms": round(latency / calls, 2) if calls else 0.0,
            "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
        }

    def metrics(self) -> dict:
        rows = self.conn.execute("SELECT * FROM llm_calls").fetchall()
        today = datetime.now().strftime("%Y-%m-%d")
        today_rows = [r for r in rows if r["created_at"].startswith(today)]

        by_agent: dict[str, dict] = {}
        grouped: dict[str, list] = defaultdict(list)
        for r in rows:
            grouped[r["agent"] or "unknown"].append(r)
        for agent, items in grouped.items():
            agg = self._aggregate(items)
            by_agent[agent] = {
                "calls": agg["calls"],
                "total_tokens": agg["total_tokens"],
                "avg_latency_ms": agg["avg_latency_ms"],
                "total_cost_usd": agg["total_cost_usd"],
            }
        by_model: dict[str, int] = {}
        for r in rows:
            by_model[r["model"]] = by_model.get(r["model"], 0) + 1
        return {
            "all_time": self._aggregate(rows),
            "today": self._aggregate(today_rows),
            "by_agent": by_agent,
            "by_model": by_model,
        }

    def daily(self, days: int = 7) -> list[dict]:
        rows = self.conn.execute(
            """SELECT substr(created_at, 1, 10) AS day,
                      COUNT(*) AS calls,
                      SUM(success) AS success_calls,
                      SUM(total_tokens) AS total_tokens,
                      ROUND(SUM(cost_usd), 6) AS cost_usd,
                      ROUND(AVG(latency_ms), 2) AS avg_latency_ms
               FROM llm_calls GROUP BY day ORDER BY day DESC LIMIT ?""",
            (days,),
        ).fetchall()
        return [dict(r) for r in rows]

    def recent(self, limit: int = 20) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM llm_calls ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["success"] = bool(d["success"])
            out.append(d)
        return out

    def clear(self) -> None:
        self.conn.execute("DELETE FROM llm_calls")
        self.conn.commit()