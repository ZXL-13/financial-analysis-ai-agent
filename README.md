# 📈 金融分析 AI Agent · 多智能体投研工作台

输入一句大白话——「帮我出一份贵州茅台的研报」「宁德时代风险大不大」「招商银行现在能不能买」——系统会自动识别股票和你想知道什么，调度 **投研 / 风控 / 策略 / 报告** 四个 Agent 协作，最后给出一份带评分、关键价位、参考依据和免责声明的分析报告。

> 内置 6 只股票的样例行情与财务数据（本地生成、每次运行结果一致），不依赖行情接口或向量数据库；不配置大模型 Key 也能完整运行。

## 能做什么

- **先识别，再分工**：从问题里认出股票（代码 / 名称 / 别名，如"茅台""宁王""招行""BYD"）和你想要的深度——
  「研报/报告/全面分析」→ 四个 Agent 全跑；「能不能买/仓位/止损」→ 投研 + 风控 + 策略；「风险/回撤/稳不稳」→ 只跑风控；「估值/财报/怎么样」→ 只跑投研
- **投研 Agent**：ROE、营收增速、净利增速、PE、毛利率、股息率、均线趋势七项打分（满分 100），并检索金融知识库给出依据
- **风控 Agent**：年化波动率、最大回撤、RSI 位置、估值、资产负债率五维打分，输出风险等级（低 / 中等 / 中高 / 高 / 极高）和预警项
- **策略 Agent**：按「投研评分 × 风险评分」的规则矩阵，给出操作评级、仓位上限、买入参考区间、止损位、止盈位和三批建仓节奏
- **报告 Agent**：把前三者汇总成六段式 Markdown 研报（核心结论 / 公司与行情概览 / 投研分析 / 风险评估 / 投资策略 / 参考资料 + 免责声明），自动归档，可下载
- **金融知识库**：14 篇文档（指标词典、法律法规、交易规则、估值方法、行业与公司、投资策略、合规），支持查询改写、混合检索与重排
- **DataOps 管道**：对 6 只股票的日线做抽取、校验（拦截脏数据）、计算技术指标后写入 SQLite，幂等可重跑
- **LLMOps 监控**：每次模型调用的 tokens、耗时、成本、成功率全部记账，可按 Agent / 模型 / 日期查看
- **大模型只做润色**：评分、价位、规则全部来自确定性计算；配置 `LLM_API_KEY` 后由大模型润色措辞，调用失败自动回退模板
- **两套入口**：Streamlit 可视化看板（K 线、MA、RSI、对话、研报、知识库、LLMOps）+ FastAPI 接口

## 处理流程

```mermaid
flowchart LR
    U[用户提问 / 看板] --> CS[会话服务<br/>消息落 SQLite · 研报归档]
    CS --> O[编排器<br/>识别股票 + 判断意图]
    O --> R[投研 Agent<br/>基本面 + 估值 + 技术面 → 0–100]
    O --> K[风控 Agent<br/>波动率 / 回撤 / RSI / 估值 / 负债率 → 0–100]
    R --> S[策略 Agent<br/>动作矩阵 → 仓位 / 买点 / 止损 / 止盈]
    K --> S
    R & K & S --> RP[报告 Agent<br/>Markdown 研报 + 免责声明]
    R -.检索.-> RAG[混合检索器<br/>查询改写 + BM25 + 哈希向量 + RRF + 重排]
    RAG --> KB[14 篇金融知识库]
    R & K & S -.润色 / 记账.-> LLM[LLM 接口<br/>离线模板 / OpenAI 兼容]
    LLM --> OPS[LLMOps 监控<br/>tokens · 耗时 · 成本 · 成功率]
    DATA[DataOps 管道<br/>行情 → 校验 → 指标 → SQLite] --> O
    DATA --> DASH[📊 行情看板 K 线 / MA / RSI]
```

## 快速开始

```bash
# 1. 安装依赖（Python 3.10+）
pip install -r requirements.txt

# 2. 启动可视化看板 → http://localhost:8501
streamlit run app/streamlit_app.py

# 3. 或者启动 REST API → http://localhost:8000/docs
uvicorn app.api:app --reload --port 8000

# 4. 跑测试
pytest -q            # 39 passed
```

首次启动会自动运行一次数据管道（约 0.1 秒），数据库文件生成在 `data/financial.db`。

### 可选：接入真实大模型（DeepSeek / Qwen / GPT 等 OpenAI 兼容接口）

```bash
cp .env.example .env            # Windows: copy .env.example .env
# 编辑 .env：
#   LLM_API_KEY=sk-xxxx
#   LLM_BASE_URL=https://api.deepseek.com
#   LLM_MODEL=deepseek-chat
```

配好后各 Agent 会把模板文本交给模型润色（提示词要求"只能基于给定数据改写，不得编造数字"）；遇到 401、超时等异常会自动回退模板，并在 LLMOps 中记为失败、成本为 0。

## 内置股票池与示例输出

| 代码 | 名称 | 行业 | 参考价（元） | PE | ROE | 投研评分 | 风险评分 | 操作评级 |
|---|---|---|---|---|---|---|---|---|
| 600519 | 贵州茅台 | 食品饮料·白酒 | 1486.00 | 21.5 | 31.2% | 86 优秀 | 21.5 低风险 | 积极关注 |
| 300750 | 宁德时代 | 电力设备·动力电池 | 268.40 | 23.8 | 21.4% | 78 优秀 | 45.4 中高风险 | 小仓位试探 |
| 601318 | 中国平安 | 非银金融·保险 | 54.60 | 8.4 | 13.2% | 72 良好 | 26.8 低风险 | 积极关注 |
| 002594 | 比亚迪 | 汽车·新能源车 | 292.10 | 24.9 | 20.8% | 89 优秀 | 32.3 中等风险 | 逢低分批 |
| 688981 | 中芯国际 | 电子·半导体 | 86.30 | 78.5 | 5.8% | 46 中性 | 64.1 高风险 | 谨慎观望 |
| 600036 | 招商银行 | 银行·股份制银行 | 41.20 | 7.2 | 14.6% | 64 良好 | 19.5 低风险 | 逢低分批 |

> 以上为内置样例数据下的确定性结果，换成真实数据后结论会变化；所有输出仅供学习交流，不构成投资建议。

## 可以这样问

| 问题 | 意图 | 执行的 Agent |
|---|---|---|
| 帮我出一份贵州茅台的研报 | full_report | 投研 → 风控 → 策略 → 报告 |
| 宁德时代风险大不大 | risk | 风控 |
| 招商银行现在能不能买 | strategy | 投研 → 风控 → 策略 |
| 中芯国际估值贵不贵 | research | 投研 |
| 支持哪些股票 | catalog | 返回股票池清单，不调用 Agent |

## API 一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查（模型提供方、知识库统计） |
| POST | `/api/v1/chat` | 对话：`{message, session_id?, agent_type?, enable_rag?}` → 回答 + agents + sources + trace + report_id |
| GET | `/api/v1/sessions`、`/api/v1/sessions/{id}/messages` | 会话列表 / 会话消息记录 |
| POST | `/api/v1/agent/invoke` | 直接调用编排器（可指定 `agent_types`） |
| GET | `/api/v1/agent/types` | 四个 Agent 的名称与职责 |
| POST | `/api/v1/rag/query` | 知识库混合检索（返回改写后的查询、关键词与各片段分数） |
| POST | `/api/v1/rag/knowledge/add`、GET `/api/v1/rag/knowledge/stats` | 追加文档 / 知识库统计 |
| GET | `/api/v1/llmops/metrics`、`/daily`、`/recent` | LLMOps 汇总指标 / 按天统计 / 最近调用明细 |
| GET | `/api/v1/data/stocks`、`/api/v1/data/stock/{code}` | 股票池 / 个股详情（基本面 + 指标快照 + 日线） |
| POST | `/api/v1/data/pipeline/run`、GET `/runs` | 手动运行数据管道 / 运行记录 |
| GET | `/api/v1/reports`、`/api/v1/reports/{id}` | 研报列表 / 研报详情 |

## 项目结构

```
financial-analysis-ai-agent/
├── app/
│   ├── config.py              # 配置与 .env 读取
│   ├── llm.py                 # LLM 接口：OpenAI 兼容 + 离线模板 + 失败回退
│   ├── chat.py                # 会话服务：会话/消息/研报 SQLite + 编排调度
│   ├── api.py                 # FastAPI 接口（18 个）
│   ├── streamlit_app.py       # 可视化看板（5 个标签页）
│   ├── dataops/
│   │   ├── stocks.py          # 6 只股票样例基本面 + 带市场因子的随机游走行情
│   │   └── pipeline.py        # ETL 管道 + MA/RSI/波动率/回撤/Beta + 快照
│   ├── rag/
│   │   ├── knowledge_base.py  # 14 篇金融文档 + 段落切分 + 追加文档
│   │   ├── query_rewrite.py   # 别名归一 + 口语扩展 + 关键词抽取
│   │   ├── retriever.py       # BM25 + 哈希向量 + RRF + 重排
│   │   └── textutil.py        # 中文 bigram / 英文数字分词
│   ├── agents/
│   │   ├── base.py            # AgentResult + BaseAgent（润色与监控钩子）
│   │   ├── researcher.py      # 投研 Agent
│   │   ├── risk_agent.py      # 风控 Agent
│   │   ├── strategist.py      # 策略 Agent
│   │   ├── report_agent.py    # 报告 Agent
│   │   └── orchestrator.py    # 编排器：识别标的 → 意图路由 → 调度 → 汇总
│   └── llmops/
│       └── monitor.py         # 调用日志 + 汇总/按天/最近 + 成本
├── tests/                     # 39 个测试
├── requirements.txt
├── .env.example
└── README.md
```

## 测试

`pytest -q` → **39 passed**，全部本地运行（约 3 秒）：

- `test_dataops.py`（7）：股票池与别名、行情确定性与 OHLC 合法性、校验规则、管道计数与幂等、SMA/RSI/回撤/Beta 数学、指标与快照
- `test_rag.py`（7）：分词、知识库构建与追加、查询改写、各类问题的检索相关性、类别过滤、阈值、关闭重排时回退 RRF
- `test_llm_ops.py`（5）：离线润色、MockTransport 验证请求结构、401 与网络异常回退、监控聚合/按天/最近、成本估算
- `test_agents.py`（11）：投研评分范围、风险等级映射与排序、预警项、动作矩阵与边界、标的与意图识别、完整研报四 Agent 顺序、子集调用、股票目录、异常、监控记账
- `test_chat_api.py`（9）：会话落库/多轮/研报归档/校验错误/LLMOps 计数、知识追加与检索、个股详情与管道、FastAPI 全部接口与 400/404/422

## 设计说明

- **用样例数据而不是实时行情**：Wind/Tushare 需要 token 且数据不可复现；这里用「共同市场因子 + 个股 beta + 特质波动」生成 150 日 OHLCV，让 Beta、波动率、回撤有区分度；接真实数据源只需替换 `stocks.generate_history` 或在 `pipeline.extract` 接入 Tushare。
- **评分不让大模型自由发挥**：投研、风控、策略全部是确定性规则，大模型只润色（提示词禁止改数字），保证可测试、可解释、不幻觉。
- **"稠密向量"用哈希词袋近似**：不引入 BGE/Chroma 也能保留「稀疏 + 稠密 + RRF + 重排」的完整链路，换真实 embedding 只需替换 `_dense_scores()`。
- **单文件 SQLite**：同时存放行情、会话、研报、LLMOps 日志，零依赖；生产可平滑换 PostgreSQL + Redis。
- **当前范围**：只覆盖股票池内 6 只标的，未接入全市场代码表与实时新闻舆情，也未实现多股票组合对比和 SSE 流式输出。
