import pytest

from app.agents.orchestrator import Orchestrator, StockNotFoundError
from app.agents.researcher import compute_research
from app.agents.risk_agent import compute_risk, risk_level
from app.agents.strategist import build_strategy, decide_action
from app.dataops.pipeline import DataPipeline, load_summary
from app.dataops.stocks import STOCKS
from app.llm import LLMClient
from app.llmops.monitor import LLMOpsMonitor
from app.rag.retriever import HybridRetriever


@pytest.fixture
def db_path(tmp_path):
    p = tmp_path / "agents.db"
    pipe = DataPipeline(p)
    pipe.run()
    pipe.close()
    return p


def _snap(db_path, code):
    return load_summary(db_path, code)


# ---------------------------------------------------------------- research
def test_research_scores_in_range_for_all_stocks(db_path):
    ratings = set()
    for code in STOCKS:
        res = compute_research(STOCKS[code], _snap(db_path, code))
        assert 0 <= res["score"] <= 100
        assert sum(i["points"] for i in res["items"]) == res["score"]
        assert len(res["items"]) == 7
        ratings.add(res["rating"])
    assert ratings <= {"优秀", "良好", "中性", "偏弱"}


def test_moutai_research_is_strong(db_path):
    res = compute_research(STOCKS["600519"], _snap(db_path, "600519"))
    assert res["score"] >= 75 and res["rating"] == "优秀"


# ---------------------------------------------------------------- risk
def test_risk_level_mapping():
    assert risk_level(10) == "低风险"
    assert risk_level(29.9) == "低风险"
    assert risk_level(30) == "中等风险"
    assert risk_level(45) == "中高风险"
    assert risk_level(55) == "高风险"  # 55 → 高风险（<70）
    assert risk_level(70) == "极高风险"


def test_risk_scores_ordering_and_alerts(db_path):
    r_smic = compute_risk(STOCKS["688981"], _snap(db_path, "688981"))
    r_cmb = compute_risk(STOCKS["600036"], _snap(db_path, "600036"))
    r_nd = compute_risk(STOCKS["300750"], _snap(db_path, "300750"))
    assert r_smic["score"] > r_nd["score"] > r_cmb["score"]
    assert r_smic["level"] in ("高风险", "极高风险")
    assert r_cmb["level"] == "低风险"
    assert sum(i["points"] for i in r_smic["items"]) == pytest.approx(r_smic["score"], abs=0.11)
    for r in (r_smic, r_nd, r_cmb):
        assert all(0 <= i["points"] <= i["max"] for i in r["items"])
        assert len(r["items"]) == 5


def test_risk_high_vol_alert_and_rsi_extremes():
    meta = STOCKS["688981"]
    base = {
        "close": 80.0, "ma20": 78.0, "ma60": 75.0, "rsi14": 50.0, "vol20": 0.5, "avg_vol20": 0.5,
        "beta": 1.2, "beta_avg": 1.2, "drawdown": -0.2, "max_drawdown": -0.35, "return_20d": 0.1,
        "return_60d": 0.2, "high_150": 100.0, "low_150": 60.0, "pct_chg": 1.0, "bars": 150,
    }
    r = compute_risk(meta, base)
    high_items = [i["name"] for i in r["items"] if i["level"] == "高"]
    assert "年化波动率" in high_items and "最大回撤" in high_items and "估值 PE(TTM)" in high_items

    r_overbought = compute_risk(STOCKS["600519"], {**base, "rsi14": 80.0, "avg_vol20": 0.1, "max_drawdown": -0.02})
    r_neutral = compute_risk(STOCKS["600519"], {**base, "rsi14": 50.0, "avg_vol20": 0.1, "max_drawdown": -0.02})
    assert r_overbought["score"] > r_neutral["score"]


# ---------------------------------------------------------------- strategy
def test_decide_action_matrix():
    assert decide_action(80, 20) == "积极关注"
    assert decide_action(80, 72) == "回避"
    assert decide_action(80, 60) == "谨慎观望"
    assert decide_action(80, 50) == "小仓位试探"
    assert decide_action(50, 50) == "谨慎观望"
    assert decide_action(80, 40) == "逢低分批"
    assert decide_action(55, 40) == "轻仓观望"
    assert decide_action(40, 40) == "观望"
    assert decide_action(65, 25) == "逢低分批"
    assert decide_action(30, 25) == "观望"


def test_build_strategy_fields(db_path):
    meta, snap = STOCKS["600519"], _snap(db_path, "600519")
    rs = compute_research(meta, snap)
    rk = compute_risk(meta, snap)
    st = build_strategy(meta, snap, {"score": rs["score"]}, {"score": rk["score"]})
    price = meta["price"]
    assert st["position_pct"] <= 20
    assert st["stop_loss"] < price < st["take_profit"]
    assert st["buy_zone"] == [round(price * 0.95, 2), round(price * 0.99, 2)]
    assert 8.0 <= st["stop_loss_pct"] <= 15.0
    assert len(st["rhythm"]) == 3 and len(st["watch"]) == 4

    st_high = build_strategy(meta, snap, {"score": 80}, {"score": 72})
    assert st_high["action"] == "回避" and st_high["position_pct"] == 0 and st_high["buy_zone"] is None
    st_low = build_strategy(meta, snap, {"score": 40}, {"score": 35})
    assert st_low["action"] == "观望" and st_low["position_pct"] == 0


# ---------------------------------------------------------------- orchestrator helpers
def test_resolve_stock_and_intents(db_path):
    assert Orchestrator.resolve_stock("茅台贵不贵")["code"] == "600519"
    assert Orchestrator.resolve_stock("分析一下 300750")["code"] == "300750"
    assert Orchestrator.resolve_stock("招行怎么样")["code"] == "600036"
    assert Orchestrator.resolve_stock("今天天气如何") is None

    assert Orchestrator.detect_intent("帮我出一份贵州茅台的研报")[0] == "full_report"
    assert Orchestrator.detect_intent("宁德时代风险大不大") == ("risk", ["risk"])
    assert Orchestrator.detect_intent("招商银行现在能不能买") == ("strategy", ["researcher", "risk", "strategist"])
    assert Orchestrator.detect_intent("中芯国际估值贵不贵") == ("research", ["researcher"])
    assert Orchestrator.detect_intent("贵州茅台怎么样") == ("research", ["researcher"])
    assert Orchestrator.detect_intent("贵州茅台") == ("research", ["researcher", "risk"])


# ---------------------------------------------------------------- orchestrator end-to-end
def test_full_report_runs_four_agents_in_order(db_path):
    mon = LLMOpsMonitor(db_path)
    orch = Orchestrator(str(db_path), llm=LLMClient(), monitor=mon, retriever=HybridRetriever())
    res = orch.run("帮我出一份贵州茅台的研报", session_id="s1")
    assert res["intent"] == "full_report"
    assert res["stock"] == {"code": "600519", "name": "贵州茅台", "industry": "食品饮料", "sector": "白酒"}
    assert [a["agent"] for a in res["agents"]] == ["researcher", "risk", "strategist", "report"]
    text = res["final_response"]
    assert text.startswith("# 📑 贵州茅台（600519）投研分析报告")
    for kw in ("一、核心结论", "二、公司与行情概览", "三、投研分析", "四、风险评估", "五、投资策略", "六、参考资料", "免责声明", "不构成任何投资建议"):
        assert kw in text
    assert "投研评分" in text and "风险评分" in text and "止损" in text
    assert res["sources"] and res["tokens"] > 0
    assert len(res["trace"]) == 6  # 2 条编排 + 4 个 Agent
    assert res["trace"][0]["detail"] == "600519 贵州茅台"
    # 3 个推理 Agent 调用了 LLM（离线模板也会记账），报告 Agent 不调 LLM
    m = mon.metrics()
    assert m["all_time"]["calls"] == 3
    assert set(m["by_agent"]) == {"researcher", "risk", "strategist"}
    assert m["all_time"]["total_tokens"] == res["tokens"]
    assert res["latency_ms"] >= 0
    mon.close()


def test_subset_agents_catalog_errors_and_no_rag(db_path):
    orch = Orchestrator(str(db_path), llm=LLMClient())
    only_risk = orch.run("贵州茅台", agent_types=["risk"])
    assert [a["agent"] for a in only_risk["agents"]] == ["risk"]
    assert only_risk["intent"] == "custom"
    assert "风险评分" in only_risk["final_response"] and "免责声明" in only_risk["final_response"]
    assert "rsi14" in only_risk["agents"][0]["data"]["items"][2]["name"].lower() or "RSI" in only_risk["agents"][0]["data"]["items"][2]["name"]

    only_strat = orch.run("招商银行现在能不能买", agent_types=["strategist"])
    assert [a["agent"] for a in only_strat["agents"]] == ["strategist"]

    catalog = orch.run("支持哪些股票")
    assert catalog["intent"] == "catalog" and catalog["agents"] == []
    assert "贵州茅台" in catalog["final_response"] and "600519" in catalog["final_response"]

    with pytest.raises(StockNotFoundError) as ei:
        orch.run("今天天气怎么样")
    assert len(ei.value.supported) == 6

    with pytest.raises(ValueError):
        orch.run("贵州茅台", agent_types=["unknown"])

    with pytest.raises(ValueError):
        orch.run("   ")

    no_rag = orch.run("中芯国际估值贵不贵", enable_rag=False)
    assert no_rag["sources"] == []
    assert all("RAG" not in s for s in no_rag["agents"][0]["steps"])


def test_strategy_and_risk_intents_without_explicit_agents(db_path):
    orch = Orchestrator(str(db_path), llm=LLMClient())
    res = orch.run("宁德时代风险大不大")
    assert res["intent"] == "risk"
    assert [a["agent"] for a in res["agents"]] == ["risk"]

    res2 = orch.run("招商银行现在能不能买")
    assert res2["intent"] == "strategy"
    assert [a["agent"] for a in res2["agents"]] == ["researcher", "risk", "strategist"]
    assert "操作评级" in res2["final_response"]

    types = Orchestrator.agent_types()
    assert [t["type"] for t in types] == ["researcher", "risk", "strategist", "report"]
    assert all(t["name"] and t["description"] for t in types)