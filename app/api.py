"""FastAPI 接口层：对话 / Agent 编排 / RAG 知识库 / LLMOps / 金融数据 / 研报。

启动：uvicorn app.api:app --reload --port 8000   （Swagger: http://localhost:8000/docs）
"""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .agents.orchestrator import Orchestrator, StockNotFoundError
from .chat import ChatService

APP_NAME = "Financial Analysis AI Agent"
APP_VERSION = "0.1.0"


# ---------------------------------------------------------------- schemas
class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str = Field(..., min_length=1, max_length=2000)
    agent_type: Literal["researcher", "risk", "strategist", "report"] | None = None
    enable_rag: bool = True


class AgentInvokeRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    agent_types: list[Literal["researcher", "risk", "strategist", "report"]] | None = None
    session_id: str | None = None
    enable_rag: bool = True


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    category: str | None = None
    score_threshold: float = Field(default=0.0, ge=0.0, le=1.0)


class KnowledgeAddRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)
    content: str = Field(..., min_length=1)
    category: str = "自定义"


# ---------------------------------------------------------------- app factory
def create_app(service: ChatService | None = None) -> FastAPI:
    svc = service or ChatService()
    app = FastAPI(
        title=APP_NAME,
        version=APP_VERSION,
        description="基于 LLM + RAG + 多 Agent 协作的智能金融分析平台（内置行情数据，本地即可运行）",
    )
    app.state.service = svc

    @app.exception_handler(StockNotFoundError)
    async def _stock_not_found(_request, exc: StockNotFoundError):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=404, content={"detail": str(exc), "supported": exc.supported})

    @app.exception_handler(ValueError)
    async def _bad_value(_request, exc: ValueError):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # ------------------------------------------------------------ health
    @app.get("/health", summary="健康检查")
    def health():
        kb = svc.kb_stats()
        return {
            "status": "ok",
            "app": APP_NAME,
            "version": APP_VERSION,
            "llm_provider": svc.llm.provider,
            "llm_configured": svc.llm.configured,
            "stocks": 6,
            "kb_documents": kb["documents"],
            "kb_chunks": kb["chunks"],
        }

    # ------------------------------------------------------------ 对话
    @app.post("/api/v1/chat", summary="智能对话（自动编排 Agent + 可选 RAG）")
    def chat(req: ChatRequest):
        return svc.chat(message=req.message, session_id=req.session_id, agent_type=req.agent_type, enable_rag=req.enable_rag)

    @app.get("/api/v1/sessions", summary="会话列表")
    def sessions(limit: int = Query(20, ge=1, le=100)):
        return {"sessions": svc.list_sessions(limit)}

    @app.get("/api/v1/sessions/{session_id}/messages", summary="会话消息记录")
    def session_messages(session_id: str):
        return {"session_id": session_id, "messages": svc.history(session_id)}

    # ------------------------------------------------------------ Agent
    @app.post("/api/v1/agent/invoke", summary="直接调用多 Agent 编排")
    def invoke(req: AgentInvokeRequest):
        try:
            return svc.orchestrator.run(query=req.query, session_id=req.session_id or "", agent_types=req.agent_types, enable_rag=req.enable_rag)
        except StockNotFoundError:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/v1/agent/types", summary="可用 Agent 列表")
    def agent_types():
        return {"agents": Orchestrator.agent_types()}

    # ------------------------------------------------------------ RAG
    @app.post("/api/v1/rag/query", summary="混合检索知识库（查询改写 + BM25/向量 + RRF + 重排）")
    def rag_query(req: RAGQueryRequest):
        res = svc.rag_query(req.query, top_k=req.top_k, category=req.category, score_threshold=req.score_threshold)
        return {
            "query": res["query"],
            "rewritten": res["rewritten"],
            "keywords": res["keywords"],
            "chunks": res["chunks"],
            "total_retrieved": len(res["chunks"]),
            "rerank_applied": True,
        }

    @app.post("/api/v1/rag/knowledge/add", summary="向知识库追加文档")
    def rag_add(req: KnowledgeAddRequest):
        try:
            return svc.add_knowledge(req.title, req.content, req.category)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/v1/rag/knowledge/stats", summary="知识库统计")
    def rag_stats():
        return svc.kb_stats()

    # ------------------------------------------------------------ LLMOps
    @app.get("/api/v1/llmops/metrics", summary="LLMOps 聚合指标")
    def llmops_metrics():
        return svc.llmops_metrics()

    @app.get("/api/v1/llmops/daily", summary="按天统计")
    def llmops_daily(days: int = Query(7, ge=1, le=90)):
        return {"daily": svc.llmops_daily(days)}

    @app.get("/api/v1/llmops/recent", summary="最近调用明细")
    def llmops_recent(limit: int = Query(20, ge=1, le=200)):
        return {"calls": svc.llmops_recent(limit)}

    # ------------------------------------------------------------ 数据
    @app.get("/api/v1/data/stocks", summary="股票池")
    def stocks():
        return {"stocks": svc.list_stocks()}

    @app.get("/api/v1/data/stock/{code}", summary="个股详情（基本面 + 指标快照 + 日线）")
    def stock_detail(code: str, bars: int = Query(120, ge=20, le=150)):
        detail = svc.stock_detail(code, bars=bars)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"未知股票代码：{code}（支持：600519/300750/601318/002594/688981/600036）")
        return detail

    @app.post("/api/v1/data/pipeline/run", summary="手动触发 DataOps 数据管道")
    def pipeline_run():
        return svc.run_pipeline()

    @app.get("/api/v1/data/pipeline/runs", summary="数据管道运行记录")
    def pipeline_runs(limit: int = Query(10, ge=1, le=50)):
        return {"runs": svc.pipeline_runs(limit)}

    # ------------------------------------------------------------ 研报
    @app.get("/api/v1/reports", summary="研报列表")
    def reports(limit: int = Query(20, ge=1, le=100)):
        return {"reports": svc.list_reports(limit)}

    @app.get("/api/v1/reports/{report_id}", summary="研报详情")
    def report_detail(report_id: int):
        r = svc.get_report(report_id)
        if r is None:
            raise HTTPException(status_code=404, detail="研报不存在")
        return r

    return app


app = create_app()

__all__ = ["app", "create_app", "APP_NAME", "APP_VERSION"]