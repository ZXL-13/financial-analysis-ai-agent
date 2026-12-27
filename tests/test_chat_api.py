import pytest
from fastapi.testclient import TestClient

from app.agents.orchestrator import StockNotFoundError
from app.api import create_app
from app.dataops.stocks import STOCKS
from app.llm import LLMClient


# ---------------------------------------------------------------- ChatService
def test_chat_creates_session_saves_messages_and_report(service):
    res = service.chat("帮我出一份贵州茅台的研报")
    assert res["session_created"] is True
    assert res["session_id"].startswith("sess_")
    assert res["agent_type"] == "report"
    assert res["intent"] == "full_report"
    assert res["report_id"] is not None
    assert res["message"].startswith("# 📑 贵州茅台（600519）投研分析报告")
    assert res["stock"]["code"] == "600519"
    assert [a["agent"] for a in res["agents"]] == ["researcher", "risk", "strategist", "report"]
    assert res["sources"] and res["token_usage"]["total"] > 0
    assert res["latency_ms"] >= 0 and len(res["trace"]) == 6

    history = service.history(res["session_id"])
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[0]["content"] == "帮我出一份贵州茅台的研报"
    assert history[1]["agent_type"] == "report" and history[1]["tokens"] == res["token_usage"]["total"]
    assert history[1]["sources"] == res["sources"]

    sessions = service.list_sessions()
    assert len(sessions) == 1 and sessions[0]["message_count"] == 2 and "茅台" in sessions[0]["title"]

    reports = service.list_reports()
    assert len(reports) == 1 and reports[0]["stock_code"] == "600519"
    full = service.get_report(reports[0]["id"])
    assert full["content"] == res["message"]
    assert service.get_report(99999) is None


def test_chat_multiturn_and_agent_type(service):
    first = service.chat("宁德时代风险大不大")
    assert first["agent_type"] == "risk" and first["intent"] == "risk"
    sid = first["session_id"]

    second = service.chat("那招商银行呢", session_id=sid)
    assert second["session_created"] is False and second["session_id"] == sid
    assert len(service.history(sid)) == 4
    assert service.list_sessions()[0]["message_count"] == 4

    third = service.chat("再详细分析一下 300750", agent_type="report")
    assert third["agent_type"] == "report" and third["report_id"] is not None
    assert len(service.list_reports()) == 1

    no_rag = service.chat("中芯国际估值贵不贵", enable_rag=False)
    assert no_rag["sources"] == []
    assert no_rag["agent_type"] == "researcher"


def test_chat_validation_errors(service):
    with pytest.raises(ValueError):
        service.chat("   ")
    with pytest.raises(ValueError):
        service.chat("茅台研报", agent_type="hacker")
    with pytest.raises(StockNotFoundError):
        service.chat("今天天气怎么样")
    assert service.list_sessions() == []


def test_chat_llmops_monitoring_counts(service):
    service.chat("帮我出一份贵州茅台的研报")
    service.chat("宁德时代风险大不大")
    m = service.llmops_metrics()
    assert m["all_time"]["calls"] == 4  # 研报3个推理Agent + 风控1个
    assert m["all_time"]["failed_calls"] == 0
    assert m["all_time"]["total_tokens"] > 0
    assert m["today"]["calls"] == 4
    assert m["by_agent"]["researcher"]["calls"] == 1
    assert m["by_agent"]["risk"]["calls"] == 2
    assert m["by_model"] == {"offline-template": 4}
    assert len(service.llmops_recent(10)) == 4
    assert service.llmops_daily(7)[0]["calls"] == 4


def test_knowledge_add_query_and_stock_detail(service):
    before = service.kb_stats()
    info = service.add_knowledge("公司分红公告", "本公司拟每 10 股派发现金红利 30 元，股权登记日为 2027 年 1 月 8 日。", "自定义")
    assert info["chunks"] == 1
    assert service.kb_stats()["documents"] == before["documents"] + 1
    res = service.rag_query("公司分红公告 股权登记日", top_k=3)
    assert res["chunks"][0]["title"] == "公司分红公告"
    assert "股权登记日" in res["chunks"][0]["content"]

    detail = service.stock_detail("600519")
    assert detail["snapshot"]["close"] == STOCKS["600519"]["price"]
    assert len(detail["history"]) == 120
    assert detail["latest"]["date"] == "2026-12-25"
    assert detail["pe_ttm"] == 21.5 and detail["disclaimer"]
    assert service.stock_detail("999999") is None

    assert len(service.list_stocks()) == 6
    assert {"code", "name", "pct_chg", "rsi14", "ma20"} <= set(service.list_stocks()[0])

    run = service.run_pipeline()
    assert run["records_processed"] == 900 and run["status"] == "completed"
    assert len(service.pipeline_runs()) >= 2


# ---------------------------------------------------------------- FastAPI
@pytest.fixture
def client(service):
    return TestClient(create_app(service=service))


def test_health_and_agent_types(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["stocks"] == 6 and body["llm_configured"] is False
    assert body["llm_provider"] == "offline-template"
    assert body["kb_documents"] == 14 and body["kb_chunks"] >= 14

    r2 = client.get("/api/v1/agent/types")
    assert [a["type"] for a in r2.json()["agents"]] == ["researcher", "risk", "strategist", "report"]


def test_api_chat_reports_and_sessions(client):
    r = client.post("/api/v1/chat", json={"message": "帮我出一份招商银行的研报"})
    assert r.status_code == 200
    body = r.json()
    assert body["agent_type"] == "report" and body["report_id"] is not None
    assert "招商银行（600036）投研分析报告" in body["message"]
    sid = body["session_id"]

    r2 = client.post("/api/v1/chat", json={"session_id": sid, "message": "招行现在能不能买", "agent_type": "strategist"})
    assert r2.status_code == 200
    assert r2.json()["session_created"] is False and r2.json()["agent_type"] == "strategist"
    assert r2.json()["report_id"] is None

    msgs = client.get(f"/api/v1/sessions/{sid}/messages").json()["messages"]
    assert len(msgs) == 4 and msgs[0]["role"] == "user"

    reports = client.get("/api/v1/reports").json()["reports"]
    assert len(reports) == 1
    detail = client.get(f"/api/v1/reports/{reports[0]['id']}").json()
    assert "五、投资策略" in detail["content"]
    assert client.get("/api/v1/reports/99999").status_code == 404
    assert len(client.get("/api/v1/sessions").json()["sessions"]) == 1


def test_api_errors(client):
    assert client.post("/api/v1/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/v1/chat", json={"message": "   "}).status_code == 400
    r404 = client.post("/api/v1/chat", json={"message": "今天天气怎么样"})
    assert r404.status_code == 404
    assert len(r404.json()["supported"]) == 6
    assert client.post("/api/v1/chat", json={"message": "茅台", "agent_type": "hacker"}).status_code == 422
    assert client.post("/api/v1/agent/invoke", json={"query": "茅台", "agent_types": ["unknown"]}).status_code == 422
    assert client.get("/api/v1/data/stock/999999").status_code == 404


def test_api_agent_invoke_rag_llmops_data(client):
    r = client.post("/api/v1/agent/invoke", json={"query": "宁德时代风险大不大"})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "risk" and body["agents"][0]["agent"] == "risk"
    assert "风险评分" in body["final_response"] and "风险等级" in body["final_response"]

    r2 = client.post("/api/v1/agent/invoke", json={"query": "贵州茅台", "agent_types": ["researcher"]})
    assert r2.status_code == 200 and [a["agent"] for a in r2.json()["agents"]] == ["researcher"]

    rag = client.post("/api/v1/rag/query", json={"query": "最大回撤是什么意思", "top_k": 3})
    assert rag.status_code == 200
    rb = rag.json()
    assert rb["total_retrieved"] == 3 and rb["rerank_applied"] is True
    assert rb["chunks"][0]["title"] == "风险衡量指标：波动率、最大回撤与 Beta"
    assert "最大回撤" in rb["rewritten"] and rb["keywords"]

    cat = client.post("/api/v1/rag/query", json={"query": "市盈率", "top_k": 5, "category": "交易规则"}).json()
    assert cat["chunks"] and all(c["category"] == "交易规则" for c in cat["chunks"])

    add = client.post("/api/v1/rag/knowledge/add", json={"title": "交易手续费调整", "content": "自 2027 年起佣金费率下调至万分之一点五。", "category": "交易规则"})
    assert add.status_code == 200 and add.json()["chunks"] == 1
    assert client.get("/api/v1/rag/knowledge/stats").json()["documents"] == 15
    assert client.post("/api/v1/rag/knowledge/add", json={"title": " ", "content": "x"}).status_code == 400
    assert client.post("/api/v1/rag/knowledge/add", json={"title": "", "content": "x"}).status_code == 422

    metrics = client.get("/api/v1/llmops/metrics").json()
    assert metrics["all_time"]["calls"] == 2 and metrics["by_agent"]["risk"]["calls"] == 1
    assert len(client.get("/api/v1/llmops/recent", params={"limit": 1}).json()["calls"]) == 1
    assert client.get("/api/v1/llmops/daily").json()["daily"][0]["calls"] == 2

    detail = client.get("/api/v1/data/stock/600519", params={"bars": 60})
    assert detail.status_code == 200
    d = detail.json()
    assert len(d["history"]) == 60 and d["snapshot"]["close"] == 1486.0 and d["name"] == "贵州茅台"
    assert len(client.get("/api/v1/data/stocks").json()["stocks"]) == 6
    run = client.post("/api/v1/data/pipeline/run")
    assert run.status_code == 200 and run.json()["records_processed"] == 900
    assert len(client.get("/api/v1/data/pipeline/runs").json()["runs"]) >= 2