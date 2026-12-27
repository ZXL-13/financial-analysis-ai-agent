"""本地行情数据源（确定性，不联网）。

每只股票 150 个交易日的日线由固定种子的随机游走生成，并把最后一天收盘价
校准到 `price`，所以任何机器上跑出来的数字完全一致，方便写断言与复现。
"""

from __future__ import annotations

import math
import random
from datetime import date, timedelta

LAST_TRADING_DAY = date(2026, 12, 25)
TRADING_DAYS = 150

# 股票池：基本面字段为示例数据（量级参考真实公司，仅供学习交流，不构成投资建议）
STOCKS: dict[str, dict] = {
    "600519": {
        "code": "600519",
        "name": "贵州茅台",
        "aliases": ["茅台"],
        "industry": "食品饮料",
        "sector": "白酒",
        "price": 1486.00,
        "market_cap": 18670,
        "pe_ttm": 21.5,
        "pb": 7.4,
        "roe": 0.312,
        "revenue_growth": 0.092,
        "profit_growth": 0.108,
        "gross_margin": 0.918,
        "debt_ratio": 0.192,
        "dividend_yield": 0.032,
        "base_volume": 32000,
        "drift": 0.00028, "beta_mkt": 0.90,
        "daily_vol": 0.0135,
    },
    "300750": {
        "code": "300750",
        "name": "宁德时代",
        "aliases": ["宁王", "CATL"],
        "industry": "电力设备",
        "sector": "动力电池",
        "price": 268.40,
        "market_cap": 12360,
        "pe_ttm": 23.8,
        "pb": 4.6,
        "roe": 0.214,
        "revenue_growth": 0.158,
        "profit_growth": 0.201,
        "gross_margin": 0.268,
        "debt_ratio": 0.612,
        "dividend_yield": 0.014,
        "base_volume": 210000,
        "drift": 0.00055, "beta_mkt": 1.35,
        "daily_vol": 0.0265,
    },
    "601318": {
        "code": "601318",
        "name": "中国平安",
        "aliases": ["平安"],
        "industry": "非银金融",
        "sector": "保险",
        "price": 54.60,
        "market_cap": 9950,
        "pe_ttm": 8.4,
        "pb": 1.08,
        "roe": 0.132,
        "revenue_growth": 0.058,
        "profit_growth": 0.074,
        "gross_margin": 0.395,
        "debt_ratio": 0.815,
        "dividend_yield": 0.048,
        "base_volume": 680000,
        "drift": 0.0002, "beta_mkt": 0.95,
        "daily_vol": 0.0165,
    },
    "002594": {
        "code": "002594",
        "name": "比亚迪",
        "aliases": ["BYD"],
        "industry": "汽车",
        "sector": "新能源车",
        "price": 292.10,
        "market_cap": 8600,
        "pe_ttm": 24.9,
        "pb": 4.9,
        "roe": 0.208,
        "revenue_growth": 0.224,
        "profit_growth": 0.286,
        "gross_margin": 0.206,
        "debt_ratio": 0.702,
        "dividend_yield": 0.011,
        "base_volume": 160000,
        "drift": 0.0005, "beta_mkt": 1.20,
        "daily_vol": 0.024,
    },
    "688981": {
        "code": "688981",
        "name": "中芯国际",
        "aliases": ["中芯", "SMIC"],
        "industry": "电子",
        "sector": "半导体",
        "price": 86.30,
        "market_cap": 6890,
        "pe_ttm": 78.5,
        "pb": 4.1,
        "roe": 0.058,
        "revenue_growth": 0.168,
        "profit_growth": 0.245,
        "gross_margin": 0.218,
        "debt_ratio": 0.342,
        "dividend_yield": 0.0,
        "base_volume": 420000,
        "drift": 0.0008, "beta_mkt": 1.25,
        "daily_vol": 0.031,
    },
    "600036": {
        "code": "600036",
        "name": "招商银行",
        "aliases": ["招行"],
        "industry": "银行",
        "sector": "股份制银行",
        "price": 41.20,
        "market_cap": 10390,
        "pe_ttm": 7.2,
        "pb": 1.02,
        "roe": 0.146,
        "revenue_growth": 0.034,
        "profit_growth": 0.052,
        "gross_margin": 0.452,
        "debt_ratio": 0.902,
        "dividend_yield": 0.052,
        "base_volume": 520000,
        "drift": 0.00022, "beta_mkt": 0.85,
        "daily_vol": 0.0135,
    },
}


def _business_days(end: date, count: int) -> list[date]:
    days: list[date] = []
    cur = end
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur -= timedelta(days=1)
    return list(reversed(days))


MARKET_DRIFT = 0.0003
MARKET_VOL = 0.011


def _market_returns(days: int) -> list[float]:
    """共同市场因子（等权指数收益），让各股的 Beta 有意义。"""
    rng = random.Random(20261227)
    out: list[float] = []
    for _ in range(days):
        r = MARKET_DRIFT + MARKET_VOL * rng.gauss(0, 1)
        out.append(max(-0.06, min(0.06, r)))
    return out


def generate_history(code: str, days: int = TRADING_DAYS) -> list[dict]:
    """按固定种子生成一只股票的日线（含 days 个交易日，最后一天为 2026-12-25）。

    收益 = 个股漂移 + beta_mkt × 市场因子超额 + 特质波动，因此 Beta 大致等于 beta_mkt。
    """
    meta = STOCKS[code]
    rng = random.Random(int(code) * 100003 + 20261227)
    dates = _business_days(LAST_TRADING_DAY, days)
    market = _market_returns(days)
    beta_mkt = meta.get("beta_mkt", 1.0)
    idio_vol = meta["daily_vol"] * 0.85

    closes: list[float] = []
    price = 1.0
    for i in range(days):
        ret = meta["drift"] + beta_mkt * (market[i] - MARKET_DRIFT) + idio_vol * rng.gauss(0, 1)
        ret = max(-0.095, min(0.095, ret))  # 涨跌停约束
        price *= 1 + ret
        closes.append(price)
    scale = meta["price"] / closes[-1]

    rows: list[dict] = []
    prev_close = None
    for i, (d, raw_close) in enumerate(zip(dates, closes)):
        close = round(raw_close * scale, 2)
        if prev_close is None:
            open_ = round(close * (1 + rng.uniform(-0.008, 0.008)), 2)
        else:
            open_ = round(prev_close * (1 + rng.uniform(-0.012, 0.012)), 2)
        high = round(max(open_, close) * (1 + abs(rng.gauss(0, 0.006))), 2)
        low = round(min(open_, close) * (1 - abs(rng.gauss(0, 0.006))), 2)
        volume = int(meta["base_volume"] * (1 + abs(rng.gauss(0, 0.28))) * (1 + min(1.5, abs(close / open_ - 1) * 18)))
        rows.append(
            {
                "code": code,
                "date": d.isoformat(),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            }
        )
        prev_close = close

    # 最后一天收盘价精确校准为目标价
    rows[-1]["close"] = meta["price"]
    rows[-1]["high"] = max(rows[-1]["high"], rows[-1]["close"], rows[-1]["open"])
    rows[-1]["low"] = min(rows[-1]["low"], rows[-1]["close"], rows[-1]["open"])
    return rows


def list_stocks() -> list[dict]:
    return [
        {
            "code": m["code"],
            "name": m["name"],
            "industry": m["industry"],
            "sector": m["sector"],
            "price": m["price"],
            "pe_ttm": m["pe_ttm"],
        }
        for m in STOCKS.values()
    ]


def find_stock(token: str) -> dict | None:
    """按代码 / 名称 / 别名查找股票。"""
    token = (token or "").strip()
    if not token:
        return None
    low = token.lower()
    for meta in STOCKS.values():
        if token == meta["code"] or token == meta["name"]:
            return meta
        if any(low == a.lower() for a in meta["aliases"]):
            return meta
    return None


def annual_vol(daily_returns: list[float]) -> float:
    if len(daily_returns) < 2:
        return 0.0
    mean = sum(daily_returns) / len(daily_returns)
    var = sum((r - mean) ** 2 for r in daily_returns) / (len(daily_returns) - 1)
    return math.sqrt(var) * math.sqrt(252)