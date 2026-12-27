"""策略 Agent：把投研评分 × 风险评分映射成可执行的仓位、买入区间、止损止盈与操作节奏。"""

from __future__ import annotations

from .base import AgentResult, BaseAgent, num, pct
from .researcher import compute_research
from .risk_agent import compute_risk

# 动作 → 基础仓位上限（%）
ACTION_BASE_POSITION = {
    "积极关注": 20,
    "逢低分批": 15,
    "小仓位试探": 10,
    "轻仓观望": 5,
    "谨慎观望": 3,
    "观望": 0,
    "回避": 0,
}


def decide_action(research_score: float, risk_score: float) -> str:
    if risk_score >= 70:
        return "回避"
    if risk_score >= 55:
        return "谨慎观望"
    if risk_score >= 45:
        return "小仓位试探" if research_score >= 65 else "谨慎观望"
    if risk_score >= 30:
        if research_score >= 65:
            return "逢低分批"
        return "轻仓观望" if research_score >= 50 else "观望"
    if research_score >= 70:
        return "积极关注"
    return "逢低分批" if research_score >= 50 else "观望"


def build_strategy(meta: dict, snap: dict, research: dict, risk: dict) -> dict:
    rs, rk = research["score"], risk["score"]
    action = decide_action(rs, rk)
    factor = 1.0 if rs >= 75 else 0.8 if rs >= 60 else 0.6 if rs >= 45 else 0.4
    position = int(round(ACTION_BASE_POSITION[action] * factor))
    price = meta["price"]

    if action in ("观望", "回避", "谨慎观望"):
        buy_zone = None
    else:
        buy_zone = [round(price * 0.95, 2), round(price * 0.99, 2)]
    stop_pct = round(min(15.0, 8.0 + rk / 10), 1)
    stop_loss = round(price * (1 - stop_pct / 100), 2)
    take_pct = 25 if rs >= 75 else 20 if rs >= 60 else 15 if rs >= 45 else 10
    take_profit = round(price * (1 + take_pct / 100), 2)
    horizon = "中线（3–6 个月）" if rk < 45 else "波段（1–3 个月）"

    if action == "积极关注":
        action_text = f"积极关注，可分三批建仓（单只仓位不超过 {position}%），首批不超过计划仓位的 1/3"
    elif action == "逢低分批":
        action_text = f"逢低分批参与（单只仓位不超过 {position}%），回踩 MA20 附近缩量企稳再介入"
    elif action == "小仓位试探":
        action_text = f"小仓位试探（不超过 {position}%），等回调至均线附近或放量突破 MA60 后再分批"
    elif action == "轻仓观望":
        action_text = f"轻仓观望（不超过 {position}%），等估值或技术趋势改善的信号"
    elif action == "谨慎观望":
        action_text = f"谨慎观望（不超过 {position}%），不建议主动新建仓，等风险指标回落"
    elif action == "观望":
        action_text = "暂不参与，等待基本面或估值出现明确改善信号"
    else:
        action_text = "风险评分过高，建议回避；若已持有，可逢反弹降低仓位并严格执行止损"

    rhythm = [
        f"首批（1/3）：股价进入买入区间 {num(buy_zone[0]) if buy_zone else '—'}–{num(buy_zone[1]) if buy_zone else '—'} 且缩量企稳时",
        "二批（1/3）：回踩 MA20 不破、RSI 维持在 40–65 区间",
        "三批（1/3）：放量突破 MA60 或前高，确认趋势",
    ] if buy_zone else ["当前不满足建仓条件，先观察 2–4 周", "等待 RSI 回落至 50 以下且站稳 MA20", "风险评分回落到 55 以下再重新评估"]
    watch = [
        f"技术面：RSI14（当前 {num(snap.get('rsi14'), 1)}）、MA20（{num(snap.get('ma20'))}）、MA60（{num(snap.get('ma60'))}）",
        f"基本面：营收/净利润增速能否维持（当前 {pct(meta['revenue_growth'], signed=True)} / {pct(meta['profit_growth'], signed=True)}）",
        f"估值：PE 当前 {num(meta['pe_ttm'], 1)} 倍，警惕估值继续扩张后的回撤",
        f"风险：年化波动率 {pct(snap.get('avg_vol20') or snap.get('vol20'))}、最大回撤 {pct(-(snap.get('max_drawdown') or 0))}",
    ]
    return {
        "action": action,
        "action_text": action_text,
        "position_pct": position,
        "buy_zone": buy_zone,
        "stop_loss": stop_loss,
        "stop_loss_pct": stop_pct,
        "take_profit": take_profit,
        "take_profit_pct": take_pct,
        "horizon": horizon,
        "rhythm": rhythm,
        "watch": watch,
    }


class StrategistAgent(BaseAgent):
    agent_type = "strategist"
    name = "策略 Agent"
    description = "结合投研评分与风险评分，输出操作建议、仓位上限、买入区间、止损止盈与跟踪指标"

    def run(self, ctx: dict) -> AgentResult:
        meta: dict = ctx["stock"]
        snap: dict = ctx["snapshot"]
        session_id = ctx.get("session_id", "")

        research = ctx.get("research")
        risk = ctx.get("risk")
        if research is not None and "research_score" in research.data:
            rs = research.data["research_score"]
        else:
            rs = compute_research(meta, snap)["score"]
        if risk is not None and "risk_score" in risk.data:
            rk, level = risk.data["risk_score"], risk.data.get("risk_level", "")
        else:
            kr = compute_risk(meta, snap)
            rk, level = kr["score"], kr["level"]
        st = build_strategy(meta, snap, {"score": rs}, {"score": rk})

        steps = [f"输入：投研评分 {rs}/100、风险评分 {rk}/100（{level}）"]
        steps.append(f"动作矩阵映射：{st['action']}，仓位上限 {st['position_pct']}%")
        steps.append(f"止损 {st['stop_loss']} 元（-{st['stop_loss_pct']}%）/ 止盈 {st['take_profit']} 元（+{st['take_profit_pct']}%）")

        zone = f"{num(st['buy_zone'][0])} – {num(st['buy_zone'][1])} 元" if st["buy_zone"] else "暂不设买入区间（当前不建议新建仓）"
        rhythm = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(st["rhythm"]))
        watch = "\n".join(f"- {w}" for w in st["watch"])
        fallback = (
            f"**结论：{st['action_text']}**\n\n"
            f"| 项目 | 建议 |\n|---|---|\n"
            f"| 操作评级 | {st['action']} |\n"
            f"| 建议仓位上限 | {st['position_pct']}% |\n"
            f"| 买入参考区间 | {zone} |\n"
            f"| 止损参考 | {num(st['stop_loss'])} 元（-{st['stop_loss_pct']}%） |\n"
            f"| 止盈参考 | {num(st['take_profit'])} 元（+{st['take_profit_pct']}%） |\n"
            f"| 持有周期 | {st['horizon']} |\n\n"
            f"**操作节奏**\n{rhythm}\n\n"
            f"**关键跟踪指标**\n{watch}\n\n"
            f"*策略由「投研评分 {rs} × 风险评分 {rk}」按固定规则矩阵生成，仅供学习参考，不构成投资建议。*"
        )

        system = "你是一名资产配置顾问，只能基于给定策略数据改写，不得改变仓位、价格和评级，保留 Markdown 表格。"
        prompt = f"请把下面的策略建议整理得更易执行，保留全部数字：\n\n{fallback}"
        text, tokens, provider, latency, _ok = self._llm(system, prompt, fallback, session_id)

        return AgentResult(
            agent=self.agent_type,
            name=self.name,
            title=f"操作评级「{st['action']}」· 仓位上限 {st['position_pct']}%",
            content=text,
            data={**st, "research_score": rs, "risk_score": rk},
            steps=steps,
            tokens=tokens,
            latency_ms=latency,
            provider=provider,
            confidence=round(min(rs, 100 - rk) / 100, 2),
        )