import pytest

from app.dataops.pipeline import (
    DataPipeline,
    _betas,
    _drawdowns,
    enrich,
    ensure_data,
    load_history,
    load_latest,
    load_summary,
    rsi,
    sma,
    validate_row,
)
from app.dataops.stocks import LAST_TRADING_DAY, STOCKS, TRADING_DAYS, find_stock, generate_history, list_stocks


def test_universe_and_find_stock():
    assert len(STOCKS) == 6
    assert len(list_stocks()) == 6
    assert find_stock("600519")["name"] == "贵州茅台"
    assert find_stock("茅台")["code"] == "600519"
    assert find_stock("招行")["code"] == "600036"
    assert find_stock("BYD")["code"] == "002594"
    assert find_stock("不存在") is None


def test_history_is_deterministic_and_valid():
    a = generate_history("600519")
    b = generate_history("600519")
    assert a == b
    assert len(a) == TRADING_DAYS
    assert a[-1]["date"] == LAST_TRADING_DAY.isoformat()
    assert a[-1]["close"] == STOCKS["600519"]["price"]
    dates = [r["date"] for r in a]
    assert dates == sorted(dates) and len(set(dates)) == len(dates)
    for r in a:
        assert r["high"] >= max(r["open"], r["close"])
        assert r["low"] <= min(r["open"], r["close"])
        assert r["volume"] > 0


def test_validate_row_rules():
    good = {"code": "600519", "date": "2026-12-25", "open": 10, "high": 11, "low": 9, "close": 10.5, "volume": 100}
    assert validate_row(good) is None
    assert validate_row({**good, "high": 8}) == "ohlc inconsistent"
    assert validate_row({**good, "low": 12}) == "ohlc inconsistent"
    assert validate_row({**good, "volume": -1}) == "negative volume"
    assert validate_row({**good, "code": "999999"}) == "unknown code"
    assert validate_row({**good, "close": None}) == "missing close"


def test_pipeline_run_extract_validate_transform_load(db_path):
    pipe = DataPipeline(db_path)
    run = pipe.run()
    assert run["status"] == "completed"
    assert run["records_extracted"] == 6 * (TRADING_DAYS + 1)
    assert run["records_processed"] == 6 * TRADING_DAYS
    assert run["records_failed"] == 6
    assert "ohlc inconsistent" in run["notes"]
    assert run["duration_ms"] >= 0
    assert len(pipe.runs()) == 1
    pipe.close()

    rows = load_history(db_path, "600519")
    assert len(rows) == TRADING_DAYS
    last = load_latest(db_path, "600519")
    assert last["close"] == STOCKS["600519"]["price"]
    assert last["ma5"] is not None and last["ma20"] is not None and last["ma60"] is not None
    assert 0 <= last["rsi14"] <= 100
    assert last["beta"] is not None


def test_pipeline_is_idempotent_and_ensure_data(db_path):
    pipe = DataPipeline(db_path)
    pipe.run()
    pipe.run()
    n = pipe.conn.execute("SELECT COUNT(*) AS c FROM stock_daily").fetchone()["c"]
    assert n == 6 * TRADING_DAYS
    assert len(pipe.runs()) == 2
    pipe.close()
    ensure_data(db_path)  # 已有数据，不应再新增 run
    pipe = DataPipeline(db_path)
    assert len(pipe.runs()) == 2
    pipe.close()


def test_indicator_math():
    assert sma([1, 2, 3, 4, 5], 5) == [None, None, None, None, 3.0]
    assert sma([1, 2, 3, 4, 5], 3)[-1] == 4.0
    up = rsi([float(i) for i in range(1, 30)], 14)
    assert up[:14] == [None] * 14
    assert up[-1] == 100.0
    down = rsi([float(100 - i) for i in range(40)], 14)
    assert down[-1] == 0.0
    flat = rsi([10.0] * 30, 14)
    assert flat[-1] == 100.0  # 平均跌幅为 0 时按 100 处理
    assert _drawdowns([10, 12, 9, 14, 7]) == [0.0, 0.0, -0.25, 0.0, -0.5]
    rs = [0.01 if i % 2 == 0 else -0.008 for i in range(80)]
    betas = _betas(rs, rs, window=60)
    assert betas[58] is None
    assert betas[59] == pytest.approx(1.0, abs=1e-3)
    assert _betas([0.0] * 80, [0.0] * 80, window=60)[59] is None  # 基准无波动时不给 beta


def test_enrich_and_summary(db_path):
    rows = generate_history("300750")
    enriched = enrich(rows)
    assert all(e["ma5"] is None for e in enriched[:4])
    assert enriched[-1]["ma60"] is not None
    assert all(0 <= e["rsi14"] <= 100 for e in enriched if e["rsi14"] is not None)

    pipe = DataPipeline(db_path)
    pipe.run()
    pipe.close()
    snap = load_summary(db_path, "300750")
    assert snap["bars"] == TRADING_DAYS
    assert snap["close"] == STOCKS["300750"]["price"]
    assert snap["max_drawdown"] <= 0
    assert snap["drawdown"] <= 0
    assert snap["high_150"] >= snap["low_150"]
    assert snap["avg_vol20"] > 0
    assert snap["beta_avg"] is not None
    assert snap["return_20d"] == pytest.approx(snap["close"] / load_history(db_path, "300750")[-21]["close"] - 1, abs=1e-4)