"""DataOps 数据管道：Extract → Validate → Transform → Load。

把行情数据落进 SQLite 的 `stock_daily` 表，并计算技术指标：
MA5 / MA20 / MA60、RSI14、日收益率、20 日年化波动率、回撤、Beta（相对等权指数）。
"""

from __future__ import annotations

import math
import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path

from .stocks import STOCKS, TRADING_DAYS, annual_vol, generate_history

DDL = """
CREATE TABLE IF NOT EXISTS stock_daily (
    code TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume INTEGER NOT NULL,
    ma5 REAL, ma20 REAL, ma60 REAL,
    rsi14 REAL,
    daily_return REAL,
    vol20 REAL,
    drawdown REAL,
    beta REAL,
    PRIMARY KEY (code, date)
);
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id TEXT PRIMARY KEY,
    pipeline_name TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    records_extracted INTEGER DEFAULT 0,
    records_processed INTEGER DEFAULT 0,
    records_failed INTEGER DEFAULT 0,
    duration_ms REAL DEFAULT 0,
    notes TEXT
);
"""


# ---------------------------------------------------------------- indicators
def sma(values: list[float], n: int) -> list[float | None]:
    out: list[float | None] = []
    for i in range(len(values)):
        if i + 1 < n:
            out.append(None)
        else:
            out.append(round(sum(values[i + 1 - n : i + 1]) / n, 4))
    return out


def rsi(closes: list[float], n: int = 14) -> list[float | None]:
    """Wilder 平滑 RSI。前 n 天没有值。"""
    out: list[float | None] = [None] * len(closes)
    if len(closes) <= n:
        return out
    gains: list[float] = []
    losses: list[float] = []
    for i in range(1, n + 1):
        diff = closes[i] - closes[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
    avg_gain = sum(gains) / n
    avg_loss = sum(losses) / n
    out[n] = _rsi_value(avg_gain, avg_loss)
    for i in range(n + 1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gain, loss = max(diff, 0.0), max(-diff, 0.0)
        avg_gain = (avg_gain * (n - 1) + gain) / n
        avg_loss = (avg_loss * (n - 1) + loss) / n
        out[i] = _rsi_value(avg_gain, avg_loss)
    return out


def _rsi_value(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100 - 100 / (1 + rs), 2)


def _rolling_vol(returns: list[float], window: int = 20) -> list[float | None]:
    out: list[float | None] = []
    for i in range(len(returns)):
        if i + 1 < window:
            out.append(None)
        else:
            out.append(round(annual_vol(returns[i + 1 - window : i + 1]), 4))
    return out


def _drawdowns(closes: list[float]) -> list[float]:
    out: list[float] = []
    peak = closes[0]
    for c in closes:
        peak = max(peak, c)
        out.append(round(c / peak - 1, 4))
    return out


def _betas(returns: list[float], index_returns: list[float], window: int = 60) -> list[float | None]:
    out: list[float | None] = []
    for i in range(len(returns)):
        if i + 1 < window:
            out.append(None)
            continue
        rs = returns[i + 1 - window : i + 1]
        ms = index_returns[i + 1 - window : i + 1]
        mr = sum(rs) / window
        mm = sum(ms) / window
        cov = sum((a - mr) * (b - mm) for a, b in zip(rs, ms)) / window
        var = sum((b - mm) ** 2 for b in ms) / window
        out.append(round(cov / var, 4) if var > 1e-12 else None)
    return out


def enrich(rows: list[dict], index_returns: list[float] | None = None) -> list[dict]:
    """给原始日线补上指标字段（不修改入参）。"""
    closes = [r["close"] for r in rows]
    ma5, ma20, ma60 = sma(closes, 5), sma(closes, 20), sma(closes, 60)
    rsi14 = rsi(closes, 14)
    returns: list[float] = [0.0]
    for i in range(1, len(closes)):
        returns.append(round(closes[i] / closes[i - 1] - 1, 5))
    vol20 = _rolling_vol(returns, 20)
    dds = _drawdowns(closes)
    betas = _betas(returns, index_returns) if index_returns else [None] * len(rows)
    out: list[dict] = []
    for i, r in enumerate(rows):
        item = dict(r)
        item.update(
            ma5=ma5[i],
            ma20=ma20[i],
            ma60=ma60[i],
            rsi14=rsi14[i],
            daily_return=returns[i],
            vol20=vol20[i],
            drawdown=dds[i],
            beta=betas[i],
        )
        out.append(item)
    return out


# ---------------------------------------------------------------- validation
def validate_row(row: dict) -> str | None:
    """返回 None 表示通过，否则返回失败原因。"""
    for k in ("code", "date", "open", "high", "low", "close"):
        if row.get(k) in (None, ""):
            return f"missing {k}"
    if row["code"] not in STOCKS:
        return "unknown code"
    if min(row["open"], row["high"], row["low"], row["close"]) <= 0:
        return "non-positive price"
    if row["high"] < max(row["open"], row["close"]) or row["low"] > min(row["open"], row["close"]):
        return "ohlc inconsistent"
    if row.get("volume", 0) < 0:
        return "negative volume"
    return None


# ---------------------------------------------------------------- pipeline
class DataPipeline:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(DDL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # -- Extract
    def extract(self) -> list[dict]:
        """从数据源抽取原始日线，并附带 1 条每只股票的“脏数据”，用于验证校验逻辑。"""
        raw: list[dict] = []
        for code in STOCKS:
            rows = generate_history(code, TRADING_DAYS)
            raw.extend(rows)
            dirty = dict(rows[-1])
            dirty["date"] = "2026-12-26"
            dirty["high"] = dirty["low"] - 1.0  # 最高价低于最低价：非法
            dirty["_dirty"] = True
            raw.append(dirty)
        return raw

    # -- Validate
    def validate(self, raw: list[dict]) -> tuple[list[dict], list[dict]]:
        valid, invalid = [], []
        for row in raw:
            reason = validate_row(row)
            if reason is None:
                valid.append({k: v for k, v in row.items() if not k.startswith("_")})
            else:
                invalid.append({"code": row.get("code"), "date": row.get("date"), "reason": reason})
        return valid, invalid

    # -- Transform
    def transform(self, valid: list[dict]) -> list[dict]:
        by_code: dict[str, list[dict]] = {}
        for row in valid:
            by_code.setdefault(row["code"], []).append(row)
        for rows in by_code.values():
            rows.sort(key=lambda r: r["date"])

        # 等权指数（作为 Beta 的基准）：每个交易日的等权平均收益
        dates = sorted({r["date"] for r in valid})
        close_lookup = {code: {r["date"]: r["close"] for r in rows} for code, rows in by_code.items()}
        idx_returns: list[float] = []
        prev_avg = None
        for d in dates:
            day_closes = [close_lookup[c][d] for c in by_code if d in close_lookup[c]]
            avg = sum(day_closes) / len(day_closes)
            idx_returns.append(0.0 if prev_avg is None else round(avg / prev_avg - 1, 5))
            prev_avg = avg
        pos = {d: i for i, d in enumerate(dates)}

        result: list[dict] = []
        for rows in by_code.values():
            aligned = [idx_returns[pos[r["date"]]] for r in rows]
            result.extend(enrich(rows, aligned))
        return result

    # -- Load
    def load(self, enriched: list[dict], run_id: str) -> int:
        cur = self.conn.cursor()
        cur.execute("DELETE FROM stock_daily")  # 全量刷新，保证幂等
        cur.executemany(
            """INSERT INTO stock_daily(code, date, open, high, low, close, volume,
                   ma5, ma20, ma60, rsi14, daily_return, vol20, drawdown, beta)
               VALUES (:code, :date, :open, :high, :low, :close, :volume,
                   :ma5, :ma20, :ma60, :rsi14, :daily_return, :vol20, :drawdown, :beta)""",
            enriched,
        )
        self.conn.commit()
        return len(enriched)

    def run(self, pipeline_name: str = "daily_market_etl") -> dict:
        run_id = f"run_{datetime.now():%Y%m%d%H%M%S}_{uuid.uuid4().hex[:6]}"
        started = datetime.now()
        t0 = time.perf_counter()
        raw = self.extract()
        valid, invalid = self.validate(raw)
        enriched = self.transform(valid)
        loaded = self.load(enriched, run_id)
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        record = {
            "run_id": run_id,
            "pipeline_name": pipeline_name,
            "status": "completed",
            "started_at": started.isoformat(timespec="seconds"),
            "completed_at": datetime.now().isoformat(timespec="seconds"),
            "records_extracted": len(raw),
            "records_processed": loaded,
            "records_failed": len(invalid),
            "duration_ms": duration_ms,
            "notes": "; ".join(sorted({r["reason"] for r in invalid})) or "ok",
        }
        self.conn.execute(
            """INSERT INTO pipeline_runs(run_id, pipeline_name, status, started_at, completed_at,
                   records_extracted, records_processed, records_failed, duration_ms, notes)
               VALUES (:run_id, :pipeline_name, :status, :started_at, :completed_at,
                   :records_extracted, :records_processed, :records_failed, :duration_ms, :notes)""",
            record,
        )
        self.conn.commit()
        return record

    def runs(self, limit: int = 10) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM pipeline_runs ORDER BY started_at DESC, run_id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------- reading
def _connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_data(db_path: str | Path) -> None:
    """stock_daily 为空时自动跑一次数据管道。"""
    conn = _connect(db_path)
    conn.executescript(DDL)
    n = conn.execute("SELECT COUNT(*) AS c FROM stock_daily").fetchone()["c"]
    conn.commit()
    conn.close()
    if n == 0:
        pipe = DataPipeline(db_path)
        pipe.run()
        pipe.close()


def load_history(db_path: str | Path, code: str) -> list[dict]:
    conn = _connect(db_path)
    rows = conn.execute("SELECT * FROM stock_daily WHERE code = ? ORDER BY date", (code,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def load_latest(db_path: str | Path, code: str) -> dict | None:
    conn = _connect(db_path)
    row = conn.execute("SELECT * FROM stock_daily WHERE code = ? ORDER BY date DESC LIMIT 1", (code,)).fetchone()
    conn.close()
    return dict(row) if row else None


def load_summary(db_path: str | Path, code: str) -> dict:
    """给 Agent 用的单股快照：最新指标 + 区间涨跌 + 区间最大回撤。"""
    rows = load_history(db_path, code)
    if not rows:
        return {}
    last = rows[-1]
    closes = [r["close"] for r in rows]
    peak = closes[0]
    max_dd = 0.0
    for c in closes:
        peak = max(peak, c)
        max_dd = min(max_dd, c / peak - 1)
    vols = [r["vol20"] for r in rows if r["vol20"] is not None]
    betas = [r["beta"] for r in rows if r["beta"] is not None]
    ret_20 = round(closes[-1] / closes[-21] - 1, 4) if len(closes) > 21 else 0.0
    ret_60 = round(closes[-1] / closes[-61] - 1, 4) if len(closes) > 61 else 0.0
    high_150 = max(r["high"] for r in rows)
    low_150 = min(r["low"] for r in rows)
    return {
        "code": code,
        "date": last["date"],
        "close": last["close"],
        "prev_close": rows[-2]["close"] if len(rows) > 1 else last["close"],
        "pct_chg": round((last["close"] / rows[-2]["close"] - 1) * 100, 2) if len(rows) > 1 else 0.0,
        "ma5": last["ma5"],
        "ma20": last["ma20"],
        "ma60": last["ma60"],
        "rsi14": last["rsi14"],
        "vol20": last["vol20"],
        "beta": last["beta"],
        "drawdown": last["drawdown"],
        "max_drawdown": round(max_dd, 4),
        "avg_vol20": round(sum(vols) / len(vols), 4) if vols else None,
        "beta_avg": round(sum(betas) / len(betas), 4) if betas else None,
        "return_20d": ret_20,
        "return_60d": ret_60,
        "high_150": high_150,
        "low_150": low_150,
        "bars": len(rows),
    }