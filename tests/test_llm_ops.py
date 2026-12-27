import json

import httpx
import pytest

from app.llm import LLMClient, estimate_tokens
from app.llmops.monitor import LLMOpsMonitor, estimate_cost


def test_offline_polish_returns_fallback_and_counts_tokens():
    client = LLMClient()
    assert client.configured is False
    res = client.polish("系统提示", "请润色下面内容" * 5, "模板正文")
    assert res.text == "模板正文"
    assert res.provider == "offline-template"
    assert res.success is True
    assert res.prompt_tokens > 0 and res.completion_tokens == estimate_tokens("模板正文")
    assert res.total_tokens == res.prompt_tokens + res.completion_tokens
    assert estimate_tokens("") == 1


def _mock_transport(status=200, body=None, capture=None, exc=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if capture is not None:
            capture.append(request)
        if exc is not None:
            raise exc
        return httpx.Response(status, json=body or {})

    return httpx.MockTransport(handler)


def test_configured_polish_success():
    captured: list[httpx.Request] = []
    body = {
        "choices": [{"message": {"role": "assistant", "content": "  润色后的文本  "}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 20},
    }
    client = LLMClient(api_key="sk-test", base_url="https://api.example.com/v1", model="deepseek-chat", transport=_mock_transport(200, body, captured))
    res = client.polish("sys", "user prompt", "fallback")
    assert res.text == "润色后的文本"
    assert res.provider == "openai-compatible:deepseek-chat"
    assert (res.prompt_tokens, res.completion_tokens, res.total_tokens) == (12, 20, 32)
    assert res.success is True

    req = captured[0]
    assert str(req.url) == "https://api.example.com/v1/chat/completions"
    assert req.headers["Authorization"] == "Bearer sk-test"
    payload = json.loads(req.content)
    assert payload["model"] == "deepseek-chat"
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]


def test_configured_polish_falls_back_on_401_and_network_error():
    c401 = LLMClient(api_key="sk-bad", transport=_mock_transport(401, {"error": "invalid key"}))
    res = c401.polish("sys", "prompt", "模板")
    assert res.text == "模板" and res.success is False
    assert res.provider == "offline-fallback" and "401" in res.error

    cnet = LLMClient(api_key="sk-x", transport=_mock_transport(exc=httpx.ConnectTimeout("timeout")))
    res2 = cnet.polish("sys", "prompt", "模板2")
    assert res2.text == "模板2" and res2.success is False and res2.provider == "offline-fallback"


def test_monitor_log_metrics_daily_recent(tmp_path):
    mon = LLMOpsMonitor(tmp_path / "m.db")
    assert mon.metrics()["all_time"]["calls"] == 0

    r1 = mon.log_call("deepseek-chat", 1000, 500, latency_ms=800.0, success=True, agent="researcher", prompt_preview="茅台研报")
    mon.log_call("offline-template", 10, 20, latency_ms=1.0, success=True, agent="risk")
    mon.log_call("deepseek-chat", 100, 50, latency_ms=300.0, success=False, agent="strategist")

    m = mon.metrics()
    all_time = m["all_time"]
    assert all_time["calls"] == 3
    assert all_time["success_calls"] == 2 and all_time["failed_calls"] == 1
    assert all_time["success_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert all_time["total_tokens"] == 1500 + 30 + 150
    assert all_time["total_cost_usd"] == pytest.approx(estimate_cost("deepseek-chat", 1000, 500) + estimate_cost("deepseek-chat", 100, 50))
    assert all_time["avg_latency_ms"] == round((800 + 1 + 300) / 3, 2)
    assert m["today"]["calls"] == 3
    assert set(m["by_agent"]) == {"researcher", "risk", "strategist"}
    assert m["by_model"]["deepseek-chat"] == 2

    daily = mon.daily(7)
    assert len(daily) == 1 and daily[0]["calls"] == 3 and daily[0]["success_calls"] == 2

    recent = mon.recent(2)
    assert len(recent) == 2
    assert recent[0]["agent"] == "strategist" and recent[0]["success"] is False

    assert r1["total_tokens"] == 1500 and r1["success"] is True
    mon.clear()
    assert mon.metrics()["all_time"]["calls"] == 0
    mon.close()


def test_estimate_cost_offline_is_free():
    assert estimate_cost("offline-template", 9999, 9999) == 0.0
    assert estimate_cost("offline-fallback", 9999, 9999) == 0.0
    assert estimate_cost("deepseek-chat", 1000, 500) == pytest.approx(0.00027 + 0.00055)
    assert estimate_cost("deepseek-reasoner", 1000, 1000) == pytest.approx(0.00055 + 0.0022)