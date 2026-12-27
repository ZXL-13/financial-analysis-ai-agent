"""Streamlit 可视化看板：行情看板 / 智能投研 / 研报中心 / 知识库 / LLMOps。

启动：streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from app.agents.orchestrator import StockNotFoundError  # noqa: E402
from app.chat import ChatService  # noqa: E402

st.set_page_config(page_title="金融分析 AI Agent · 多智能体投研工作台", page_icon="📈", layout="wide")


@st.cache_resource
def get_service() -> ChatService:
    return ChatService()


svc = get_service()

# ---- session_state 必须在任何 widget 之前初始化
if "chat_session_id" not in st.session_state:
    st.session_state.chat_session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("📈 金融分析 AI Agent · 多智能体投研工作台")
st.caption("内置行情数据 + 金融知识库 + 投研 / 风控 / 策略 / 报告 四个 Agent 协作 · 仅供学习交流，不构成投资建议")

stocks = svc.list_stocks()
label_to_code = {f"{s['name']}（{s['code']}）": s["code"] for s in stocks}

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ 分析设置")
    label = st.selectbox("分析标的", list(label_to_code.keys()), key="stock_sel")
    code = label_to_code[label]

    mode_label = st.radio(
        "Agent 模式",
        ["自动（按问题意图）", "投研 Agent", "风控 Agent", "策略 Agent", "报告 Agent（完整研报）"],
        key="agent_mode",
    )
    mode_map = {
        "自动（按问题意图）": None,
        "投研 Agent": "researcher",
        "风控 Agent": "risk",
        "策略 Agent": "strategist",
        "报告 Agent（完整研报）": "report",
    }
    enable_rag = st.toggle("启用 RAG 知识库检索", value=True, key="enable_rag")

    st.divider()
    if st.button("🆕 新建会话", key="new_session", use_container_width=True):
        st.session_state.chat_session_id = None
        st.session_state.messages = []
        st.toast("已新建会话")

    if st.button("🔄 重跑 DataOps 数据管道", key="run_pipeline", use_container_width=True):
        run = svc.run_pipeline()
        st.toast(f"管道完成：处理 {run['records_processed']} 条，拦截脏数据 {run['records_failed']} 条，耗时 {run['duration_ms']} ms")

    kb = svc.kb_stats()
    st.caption(f"知识库：{kb['documents']} 篇文档 / {kb['chunks']} 个片段")
    st.caption(f"LLM 提供方：{svc.llm.provider}")

tab_dash, tab_chat, tab_report, tab_kb, tab_ops = st.tabs(["📊 行情看板", "💬 智能投研", "📄 研报中心", "📚 知识库", "📈 LLMOps"])

# ================================================================ 行情看板
with tab_dash:
    detail = svc.stock_detail(code, bars=120)
    snap = detail["snapshot"]
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("最新收盘（元）", f"{snap['close']:.2f}", f"{snap['pct_chg']:+.2f}%")
    c2.metric("RSI14", f"{snap['rsi14']:.1f}" if snap.get("rsi14") is not None else "—")
    c3.metric("近 20 日涨跌", f"{snap['return_20d'] * 100:+.1f}%")
    c4.metric("年化波动率", f"{(snap.get('avg_vol20') or 0) * 100:.1f}%")
    c5.metric("150 日最大回撤", f"{snap['max_drawdown'] * 100:.1f}%")
    c6.metric("Beta", f"{snap.get('beta_avg') or 0:.2f}")

    hist = pd.DataFrame(detail["history"])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.03)
    fig.add_trace(
        go.Candlestick(
            x=hist["date"], open=hist["open"], high=hist["high"], low=hist["low"], close=hist["close"],
            name="日K", increasing_line_color="#ef5350", decreasing_line_color="#26a69a",
        ),
        row=1, col=1,
    )
    for col, color in (("ma5", "#f6c343"), ("ma20", "#42a5f5"), ("ma60", "#ab47bc")):
        fig.add_trace(go.Scatter(x=hist["date"], y=hist[col], mode="lines", name=col.upper(), line=dict(width=1.3, color=color)), row=1, col=1)
    fig.add_trace(go.Bar(x=hist["date"], y=hist["volume"], name="成交量", marker_color="#7e8fa3"), row=2, col=1)
    fig.update_layout(height=540, margin=dict(l=10, r=10, t=30, b=10), xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.06))
    fig.update_xaxes(type="category", nticks=8)
    st.plotly_chart(fig, use_container_width=True, key="kline_chart")

    rsi_fig = go.Figure()
    rsi_fig.add_trace(go.Scatter(x=hist["date"], y=hist["rsi14"], mode="lines", name="RSI14", line=dict(color="#ff9800", width=1.6)))
    rsi_fig.add_hline(y=70, line_dash="dash", line_color="#ef5350", annotation_text="超买 70")
    rsi_fig.add_hline(y=30, line_dash="dash", line_color="#26a69a", annotation_text="超卖 30")
    rsi_fig.update_layout(height=240, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(range=[0, 100]), xaxis=dict(type="category", nticks=8))
    st.plotly_chart(rsi_fig, use_container_width=True, key="rsi_chart")

    with st.expander("公司基本面与估值（示例数据）", expanded=True):
        fund = pd.DataFrame(
            [
                {"指标": "所属行业", "数值": f"{detail['industry']} · {detail['sector']}"},
                {"指标": "总市值（亿元）", "数值": f"{detail['market_cap']:,.0f}"},
                {"指标": "市盈率 PE(TTM)", "数值": f"{detail['pe_ttm']:.1f}"},
                {"指标": "市净率 PB", "数值": f"{detail['pb']:.2f}"},
                {"指标": "ROE", "数值": f"{detail['roe'] * 100:.1f}%"},
                {"指标": "毛利率", "数值": f"{detail['gross_margin'] * 100:.1f}%"},
                {"指标": "营收增速 / 净利润增速", "数值": f"{detail['revenue_growth'] * 100:+.1f}% / {detail['profit_growth'] * 100:+.1f}%"},
                {"指标": "资产负债率 / 股息率", "数值": f"{detail['debt_ratio'] * 100:.1f}% / {detail['dividend_yield'] * 100:.2f}%"},
            ]
        )
        st.dataframe(fund, hide_index=True, use_container_width=True)

# ================================================================ 智能投研
with tab_chat:
    st.markdown("**可以这样问**：帮我出一份贵州茅台的研报 ｜ 宁德时代风险大不大 ｜ 招商银行现在能不能买 ｜ 中芯国际估值贵不贵 ｜ 支持哪些股票")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"📚 参考来源（{len(msg['sources'])} 条）"):
                    for s in msg["sources"]:
                        st.markdown(f"- **《{s['title']}》**（相关度 {s['score']:.2f}）：{s['content']}")
            if msg.get("trace"):
                with st.expander("🧭 工作流执行轨迹（Agent trace）"):
                    for t in msg["trace"]:
                        st.markdown(f"- `{t['actor']}` · **{t['action']}**：{t['detail']}")

    prompt = st.chat_input("输入你的问题，例如：帮我出一份宁德时代的研报", key="chat_input")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        try:
            res = svc.chat(
                prompt,
                session_id=st.session_state.chat_session_id,
                agent_type=mode_map.get(mode_label),
                enable_rag=enable_rag,
            )
            st.session_state.chat_session_id = res["session_id"]
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": res["message"],
                    "sources": res["sources"],
                    "trace": res["trace"],
                }
            )
        except StockNotFoundError as exc:
            st.session_state.messages.append({"role": "assistant", "content": f"🤔 {exc}"})
        except ValueError as exc:
            st.session_state.messages.append({"role": "assistant", "content": f"⚠️ 请求有误：{exc}"})
        st.rerun()

# ================================================================ 研报中心
with tab_report:
    reports = svc.list_reports(limit=30)
    if not reports:
        st.info("还没有研报。去「💬 智能投研」问一句「帮我出一份贵州茅台的研报」，报告会自动归档到这里。")
    else:
        titles = {f"#{r['id']} · {r['title']}（{r['created_at'][:16].replace('T', ' ')}）": r["id"] for r in reports}
        sel = st.selectbox("选择研报", list(titles.keys()), key="report_sel")
        report = svc.get_report(titles[sel])
        st.download_button(
            "⬇️ 下载 Markdown",
            data=report["content"].encode("utf-8"),
            file_name=f"{report['stock_name']}_{report['stock_code']}_研报_{report['id']}.md",
            mime="text/markdown",
            key="report_download",
        )
        st.divider()
        st.markdown(report["content"])

# ================================================================ 知识库
with tab_kb:
    kb = svc.kb_stats()
    k1, k2, k3 = st.columns(3)
    k1.metric("文档数", kb["documents"])
    k2.metric("知识片段（chunk）", kb["chunks"])
    k3.metric("分类数", len(kb["categories"]))
    with st.expander("分类分布"):
        st.dataframe(pd.DataFrame([{"分类": k, "文档数": v} for k, v in kb["categories"].items()]), hide_index=True)

    query = st.text_input("检索知识库（查询改写 + 混合检索 + 重排）", value="", key="kb_query", placeholder="例如：市盈率是什么意思 / 茅台的分红")
    cat_options = ["全部"] + sorted({c["category"] for c in svc.kb.chunks})
    kc1, kc2 = st.columns([1, 1])
    cat = kc1.selectbox("按分类过滤", cat_options, key="kb_cat")
    top_k = kc2.slider("返回条数", 1, 10, 4, key="kb_topk")
    if query.strip():
        res = svc.rag_query(query, top_k=top_k, category=None if cat == "全部" else cat)
        st.caption(f"改写后的查询：`{res['rewritten']}`　关键词：{('、'.join(res['keywords']) or '无')}")
        if not res["chunks"]:
            st.warning("没有检索到相关片段")
        for c in res["chunks"]:
            st.markdown(f"**《{c['title']}》**　`{c['category']}`　相关度 **{c['score']:.3f}**（稀疏 {c['sparse']} / 稠密 {c['dense']} / RRF {c['rrf']}）")
            st.write(c["content"])
            st.divider()

# ================================================================ LLMOps
with tab_ops:
    m = svc.llmops_metrics()
    a, t = m["all_time"], m["today"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("累计调用", a["calls"], f"今日 {t['calls']}")
    c2.metric("累计 Tokens", f"{a['total_tokens']:,}", f"今日 {t['total_tokens']:,}")
    c3.metric("平均耗时（ms）", f"{a['avg_latency_ms']:.1f}")
    c4.metric("累计成本（USD）", f"${a['total_cost_usd']:.6f}")
    c5.metric("成功率", f"{a['success_rate'] * 100:.1f}%")

    st.markdown("**按 Agent 统计**")
    if m["by_agent"]:
        st.dataframe(pd.DataFrame([{"Agent": k, **v} for k, v in m["by_agent"].items()]), hide_index=True, use_container_width=True)
    else:
        st.caption("暂无调用记录，去「💬 智能投研」提一个问题试试。")

    st.markdown("**最近调用明细**")
    recent = svc.llmops_recent(20)
    if recent:
        df = pd.DataFrame(recent)[["created_at", "agent", "model", "prompt_tokens", "completion_tokens", "total_tokens", "latency_ms", "cost_usd", "success", "prompt_preview"]]
        df.columns = ["时间", "Agent", "模型", "输入 Tokens", "输出 Tokens", "总 Tokens", "耗时(ms)", "成本(USD)", "成功", "提示词预览"]
        st.dataframe(df, hide_index=True, use_container_width=True)
    else:
        st.caption("暂无记录")

    st.markdown("**按天统计**")
    daily = svc.llmops_daily(7)
    if daily:
        st.dataframe(pd.DataFrame(daily), hide_index=True, use_container_width=True)
    else:
        st.caption("暂无数据")