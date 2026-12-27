"""风控预警 Agent：波动率、最大回撤、RSI 位置、估值、负债率 → 风险评分 0–100 与风险等级。"""

from __future__ import annotations

from .base import AgentResult, BaseAgent, num, pct


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def risk_level(score: float) -> str:
    if score < 30:
        return "低风险"
    if score < 45:
        return "中等风险"
    if score < 55:
        return "中高风险"
    if score < 70:
        return "高风险"
    return "极高风险"


def compute_risk(meta: dict, snap: dict) -> dict:
    # 1) 波动率（均值口径更稳定）：15% 以下不计分，55% 以上满分 40
    vol = snap.get("avg_vol20") or snap.get("vol20") or 0.2
    vol_pts = round(_clamp((vol - 0.15) / (0.55 - 0.15)) * 40, 1)
    # 2) 最大回撤：8% 以内不计分，45% 以上满分 30
    mdd = abs(snap.get("max_drawdown") or 0.0)
    dd_pts = round(_clamp((mdd - 0.08) / (0.45 - 0.08)) * 30, 1)
    # 3) RSI 位置：超买/超卖都加风险分
    r = snap.get("rsi14") or 50.0
    if r >= 75:
        rsi_pts, rsi_note = 10.0, "超买区（≥75），短期回调压力大"
    elif r >= 65:
        rsi_pts, rsi_note = 6.0, "偏热（65–75），追高性价比下降"
    elif r > 30:
        rsi_pts, rsi_note = 2.0, "中性区间（30–65），多空相对平衡"
    elif r > 25:
        rsi_pts, rsi_note = 4.0, "偏冷（25–30），短线弱势"
    else:
        rsi_pts, rsi_note = 7.0, "超卖区（≤25），下跌动能强但可能有技术性反弹"
    # 4) 估值：PE 10 倍以下不计分，70 倍以上满分 12
    pe = meta["pe_ttm"]
    pe_pts = round(_clamp((pe - 10) / (70 - 10)) * 12, 1)
    # 5) 资产负债率：30% 以内不计分，90% 以上满分 8（金融行业天然偏高）
    debt = meta["debt_ratio"]
    debt_pts = round(_clamp((debt - 0.30) / (0.90 - 0.30)) * 8, 1)

    items = [
        {"name": "年化波动率", "value": pct(vol), "points": vol_pts, "max": 40,
         "level": "高" if vol >= 0.35 else "中" if vol >= 0.20 else "低",
         "comment": "股价波动幅度" + ("很大，需轻仓" if vol >= 0.35 else "中等" if vol >= 0.20 else "较小，防御属性强")},
        {"name": "最大回撤", "value": pct(-mdd), "points": dd_pts, "max": 30,
         "level": "高" if mdd >= 0.30 else "中" if mdd >= 0.15 else "低",
         "comment": "区间最坏持有体验" + ("，高位买入可能承受深度浮亏" if mdd >= 0.30 else "，回撤可控" if mdd < 0.15 else "，需设好止损")},
        {"name": "RSI14 位置", "value": num(r, 1), "points": rsi_pts, "max": 10,
         "level": "高" if rsi_pts >= 7 else "中" if rsi_pts >= 4 else "低", "comment": rsi_note},
        {"name": "估值 PE(TTM)", "value": num(pe, 1), "points": pe_pts, "max": 12,
         "level": "高" if pe >= 50 else "中" if pe >= 25 else "低",
         "comment": "估值" + ("偏高，杀估值风险大" if pe >= 50 else "合理偏高" if pe >= 25 else "偏低，安全边际较足")},
        {"name": "资产负债率", "value": pct(debt), "points": debt_pts, "max": 8,
         "level": "高" if debt >= 0.75 else "中" if debt >= 0.50 else "低",
         "comment": ("金融/高杠杆行业属常态，但利率与资产质量敏感" if meta["industry"] in ("银行", "非银金融") else "杠杆水平" + ("偏高" if debt >= 0.6 else "适中" if debt >= 0.4 else "较低，财务稳健"))},
    ]
    score = round(sum(i["points"] for i in items), 1)
    level = risk_level(score)
    return {"score": score, "level": level, "items": items, "vol": vol, "max_drawdown": mdd}


class RiskAgent(BaseAgent):
    agent_type = "risk"
    name = "风控 Agent"
    description = "波动率 / 最大回撤 / RSI / 估值 / 负债率五维打分，输出风险等级与预警项"

    def run(self, ctx: dict) -> AgentResult:
        meta: dict = ctx["stock"]
        snap: dict = ctx["snapshot"]
        session_id = ctx.get("session_id", "")
        res = compute_risk(meta, snap)

        steps = [f"计算年化波动率 {pct(res['vol'])}、最大回撤 {pct(-res['max_drawdown'])}"]
        steps.append(f"风险评分 {res['score']}/100 → {res['level']}")
        alerts = [i for i in res["items"] if i["level"] == "高"]
        steps.append(f"预警项 {len(alerts)} 个" + ("：" + "、".join(a["name"] for a in alerts) if alerts else ""))

        table = "\n".join(
            f"| {i['name']} | {i['value']} | {i['level']} | {i['points']}/{i['max']} | {i['comment']} |" for i in res["items"]
        )
        alert_lines = "\n".join(f"- ⚠️ **{a['name']}**：{a['value']}（{a['level']}）—— {a['comment']}" for a in alerts) or "- 无明显高风险项"
        fallback = (
            f"**结论：风险评分 {res['score']}/100，风险等级「{res['level']}」**\n\n"
            f"| 风险维度 | 数值 | 等级 | 风险分 | 解读 |\n|---|---|---|---|---|\n{table}\n\n"
            f"**风险预警**\n{alert_lines}\n\n"
            f"**补充参考**：Beta（近 60 日均值）{num(snap.get('beta_avg'), 2)}，"
            f"较 20 日均线 {num(snap.get('ma20'))} {'' if snap['close'] >= (snap.get('ma20') or 0) else '下方'}、"
            f"较 60 日均线 {num(snap.get('ma60'))} {'' if snap['close'] >= (snap.get('ma60') or 0) else '下方'}，"
            f"距 150 日高点 {pct(snap['close'] / snap['high_150'] - 1, signed=True)}。"
        )

        system = "你是一名风控经理，只能基于给定数据改写风险结论，不得夸大或缩小风险，保留全部数字与等级。"
        prompt = f"请把下面的风控评估整理得更清晰，保留全部数字和评级：\n\n{fallback}"
        text, tokens, provider, latency, _ok = self._llm(system, prompt, fallback, session_id)

        return AgentResult(
            agent=self.agent_type,
            name=self.name,
            title=f"风险评分 {res['score']}/100 · {res['level']}",
            content=text,
            data={
                "risk_score": res["score"],
                "risk_level": res["level"],
                "items": res["items"],
                "alerts": [a["name"] for a in alerts],
            },
            steps=steps,
            tokens=tokens,
            latency_ms=latency,
            provider=provider,
            confidence=round(1 - res["score"] / 100, 2),
        )