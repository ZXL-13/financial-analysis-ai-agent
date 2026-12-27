"""投研分析 Agent：把基本面 + 估值 + 技术面量化成 0–100 的投研评分，并引用 RAG 知识库。"""

from __future__ import annotations

from .base import AgentResult, BaseAgent, num, pct


def _score_roe(v: float) -> int:
    return 25 if v >= 0.20 else 20 if v >= 0.15 else 14 if v >= 0.10 else 8 if v >= 0.05 else 4


def _score_growth(v: float) -> int:
    return 15 if v >= 0.20 else 12 if v >= 0.10 else 8 if v >= 0.0 else 3


def _score_pe(pe: float) -> int:
    return 20 if pe <= 15 else 16 if pe <= 25 else 11 if pe <= 40 else 6 if pe <= 60 else 3


def _score_margin(v: float) -> int:
    return 10 if v >= 0.50 else 7 if v >= 0.30 else 5 if v >= 0.15 else 3


def _score_dividend(v: float) -> int:
    return 5 if v >= 0.03 else 3 if v >= 0.01 else 1


def _score_momentum(close: float, ma20: float | None, ma60: float | None) -> int:
    if ma20 is None or ma60 is None:
        return 5
    if close > ma20 > ma60:
        return 10
    if close > ma20:
        return 7
    if close > ma60:
        return 5
    return 2


def research_rating(score: float) -> str:
    if score >= 75:
        return "优秀"
    if score >= 60:
        return "良好"
    if score >= 45:
        return "中性"
    return "偏弱"


def compute_research(meta: dict, snap: dict) -> dict:
    roe = meta["roe"]
    rev = meta["revenue_growth"]
    profit = meta["profit_growth"]
    pe = meta["pe_ttm"]
    gm = meta["gross_margin"]
    div = meta["dividend_yield"]
    mom = _score_momentum(snap["close"], snap.get("ma20"), snap.get("ma60"))

    rows = [
        {"item": "净资产收益率 ROE", "value": pct(roe), "points": _score_roe(roe), "max": 25,
         "comment": "股东资本赚钱效率" + ("，属优质水平（≥15%）" if roe >= 0.15 else "，中等偏下")},
        {"item": "营收增速", "value": pct(rev, signed=True), "points": _score_growth(rev), "max": 15,
         "comment": "成长性" + ("强劲（≥20%）" if rev >= 0.20 else "中速" if rev >= 0.10 else "偏慢" if rev >= 0 else "负增长")},
        {"item": "净利润增速", "value": pct(profit, signed=True), "points": _score_growth(profit), "max": 15,
         "comment": "盈利增长" + ("强劲" if profit >= 0.20 else "稳健" if profit >= 0.10 else "放缓" if profit >= 0 else "下滑")},
        {"item": "市盈率 PE(TTM)", "value": num(pe, 1), "points": _score_pe(pe), "max": 20,
         "comment": "估值" + ("偏低（≤15）" if pe <= 15 else "合理（15–25）" if pe <= 25 else "偏高（25–40）" if pe <= 40 else "较高（>40）")},
        {"item": "毛利率", "value": pct(gm), "points": _score_margin(gm), "max": 10,
         "comment": "定价权与产品壁垒" + ("强（≥50%）" if gm >= 0.50 else "中等" if gm >= 0.30 else "一般")},
        {"item": "股息率", "value": pct(div, 2), "points": _score_dividend(div), "max": 5,
         "comment": "现金回报" + ("较高（≥3%）" if div >= 0.03 else "一般" if div >= 0.01 else "较低")},
        {"item": "技术趋势（均线）", "value": f"收盘 {num(snap['close'])} / MA20 {num(snap.get('ma20'))} / MA60 {num(snap.get('ma60'))}",
         "points": mom, "max": 10, "comment": "多头排列" if mom == 10 else "站上 MA20" if mom == 7 else "站上 MA60" if mom == 5 else "均线下方，趋势偏弱"},
    ]
    score = sum(r["points"] for r in rows)
    return {"score": score, "rating": research_rating(score), "items": rows}


class ResearchAgent(BaseAgent):
    agent_type = "researcher"
    name = "投研 Agent"
    description = "基本面 + 估值 + 技术面量化打分（0–100），检索金融知识库给出依据"

    def run(self, ctx: dict) -> AgentResult:
        meta: dict = ctx["stock"]
        snap: dict = ctx["snapshot"]
        query = ctx.get("query", "")
        session_id = ctx.get("session_id", "")
        steps: list[str] = []

        res = compute_research(meta, snap)
        steps.append(f"读取基本面与估值字段：PE {meta['pe_ttm']} / PB {meta['pb']} / ROE {pct(meta['roe'])}")
        steps.append(f"读取技术指标：RSI14 {num(snap.get('rsi14'), 1)} / MA20 {num(snap.get('ma20'))} / MA60 {num(snap.get('ma60'))}")
        steps.append(f"量化打分：{res['score']}/100（{res['rating']}）")

        sources: list[dict] = []
        if self.retriever is not None and ctx.get("enable_rag", True):
            rag_query = f"{meta['name']} {meta['industry']} 基本面 估值 行业 风险 {query}"
            chunks = self.retriever.retrieve(rag_query, top_k=3, score_threshold=0.15)
            sources = [
                {"title": c["title"], "category": c["category"], "content": c["content"][:160] + ("…" if len(c["content"]) > 160 else ""), "score": c["score"], "chunk_id": c["chunk_id"]}
                for c in chunks
            ]
            steps.append(f"RAG 检索命中 {len(chunks)} 条知识片段（混合检索 + 重排）")
            ctx["rag_sources"] = sources

        table = "\n".join(
            f"| {r['item']} | {r['value']} | {r['points']}/{r['max']} | {r['comment']} |" for r in res["items"]
        )
        refs = "\n".join(f"- 《{s['title']}》（相关度 {s['score']:.2f}）：{s['content']}" for s in sources)
        fallback = (
            f"**结论：投研评分 {res['score']}/100，评级「{res['rating']}」**\n\n"
            f"{meta['name']}（{meta['code']}）属于{meta['industry']}·{meta['sector']}，"
            f"最新收盘 {num(snap['close'])} 元（当日 {snap['pct_chg']:+.2f}%），"
            f"近 20 日涨跌 {pct(snap.get('return_20d'), signed=True)}，近 60 日涨跌 {pct(snap.get('return_60d'), signed=True)}。\n\n"
            f"| 维度 | 数值 | 得分 | 解读 |\n|---|---|---|---|\n{table}\n\n"
            f"**投研要点**\n"
            f"- 盈利能力：ROE {pct(meta['roe'])}，毛利率 {pct(meta['gross_margin'])}，"
            f"{'盈利质量优秀' if meta['roe'] >= 0.15 and meta['gross_margin'] >= 0.3 else '盈利能力中规中矩' if meta['roe'] >= 0.10 else '盈利能力偏弱，需关注改善拐点'}。\n"
            f"- 成长性：营收 {pct(meta['revenue_growth'], signed=True)}、净利润 {pct(meta['profit_growth'], signed=True)}，"
            f"{'增速较快，估值消化能力较强' if min(meta['revenue_growth'], meta['profit_growth']) >= 0.10 else '增速一般，需要便宜的价格补偿'}。\n"
            f"- 估值：PE {num(meta['pe_ttm'], 1)} 倍、PB {num(meta['pb'], 2)} 倍，股息率 {pct(meta['dividend_yield'], 2)}，"
            f"{'估值处于偏低区间' if meta['pe_ttm'] <= 15 else '估值处于合理区间' if meta['pe_ttm'] <= 25 else '估值偏高，对增长预期依赖较大'}。\n"
            f"- 技术面：{res['items'][-1]['comment']}，RSI14 为 {num(snap.get('rsi14'), 1)}"
            f"{'（超买区）' if (snap.get('rsi14') or 50) > 70 else '（超卖区）' if (snap.get('rsi14') or 50) < 30 else '（中性区）'}。\n\n"
            f"**知识库依据**\n{refs if refs else '- 未命中高相关知识片段'}"
        )

        system = "你是一名严谨的卖方研究员，只能基于给定数据改写，不得编造数字或新增事实，保留 Markdown 表格与结论。"
        prompt = f"请把下面的投研分析整理得更简洁专业，保留全部数字：\n\n{fallback}"
        text, tokens, provider, latency, _ok = self._llm(system, prompt, fallback, session_id)

        return AgentResult(
            agent=self.agent_type,
            name=self.name,
            title=f"投研评分 {res['score']}/100 · {res['rating']}",
            content=text,
            data={"research_score": res["score"], "rating": res["rating"], "items": res["items"]},
            steps=steps,
            sources=sources,
            tokens=tokens,
            latency_ms=latency,
            provider=provider,
            confidence=round(res["score"] / 100, 2),
        )