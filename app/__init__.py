"""基于 LLM 的金融分析 AI Agent。

模块划分对齐《Agent 项目 · 基于 LLM 的金融分析 AI Agent》：
- dataops/   数据管道：ETL + 技术指标（MA / RSI / 波动率 / 回撤 / Beta）
- rag/       金融知识库：查询改写 + BM25/向量混合检索 + 重排
- agents/    多 Agent 协作：投研 / 风控 / 策略 / 报告 + 编排器
- llmops/    调用监控：tokens、耗时、成本、成功率
- llm.py     大模型统一接口（离线模板 / DeepSeek 等 OpenAI 兼容接口）
- chat.py    会话服务（SQLite 落库 + 报告归档）
- api.py     FastAPI 接口
- streamlit_app.py  可视化看板
"""

__version__ = "0.1.0"