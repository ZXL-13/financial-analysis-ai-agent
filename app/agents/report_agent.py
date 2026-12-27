"""报告 Agent：把投研 / 风控 / 策略三个 Agent 的结论汇总成一份 Markdown 研报。"""

from __future__ import annotations

from .base import AgentResult, BaseAgent, num, pct

DISCLAIMER = (
    "> **免责声明**：本报告基于内置样例行情数据与规则模板生成，"
    "仅供学习交流，不构成任何投资建议或收益承诺。市场有风险，投资需谨慎。"
)


class ReportAgent(BaseAgent):
    agent_type = "report"
    name = "报告 Agent"
    description = "汇总投研、风控、策略三个 Agent 的结论，输出结构化 Markdown 研报"

    def run(self, ctx: dict) -> AgentResult:
        meta: dict = ctx["stock"]
        snap: dict = ctx["snapshot"]
        research: AgentResult | None = ctx.get("researcher")
        risk: AgentResult | None = ctx.get("risk")
        strategy: AgentResult | None = ctx.get("strategist")
        if not (research and risk and strategy):
            raise ValueError("报告 Agent 依赖投研、风控、策略三个 Agent 的结果")

        rs, rk = research.data["research_score"], risk.data["risk_score"]
        st = strategy.data
        zone = f"{num(st['buy_zone'][0])} – {num(st['buy_zone'][1])} 元" if st["buy_zone"] else "暂不建议新建仓"

        title = f"{meta['name']}（{meta['code']}）投研分析报告"
        lines: list[str] = []
        lines.append(f"# 📑 {title}")
        lines.append("")
        lines.append(f"> 报告日期：{snap['date']}　|　行业：{meta['industry']}·{meta['sector']}　|　数据口径：内置样例行情（150 个交易日）")
        lines.append("")
        lines.append("## 一、核心结论")
        lines.append("")
        lines.append(f"- **投研评分**：{rs}/100（{research.data['rating']}）　**风险评分**：{rk}/100（{risk.data['risk_level']}）")
        lines.append(f"- **操作评级**：{st['action']} —— {st['action_text']}")
        lines.append(f"- **关键价位**：现价 {num(snap['close'])} 元｜买入区间 {zone}｜止损 {num(st['stop_loss'])} 元（-{st['stop_loss_pct']}%）｜止盈 {num(st['take_profit'])} 元（+{st['take_profit_pct']}%）")
        lines.append("")
        lines.append("## 二、公司与行情概览")
        lines.append("")
        lines.append("| 指标 | 数值 | 指标 | 数值 |")
        lines.append("|---|---|---|---|")
        lines.append(f"| 收盘价 | {num(snap['close'])} 元（{snap['pct_chg']:+.2f}%） | 总市值 | {num(meta['market_cap'], 0)} 亿元 |")
        lines.append(f"| 市盈率 PE(TTM) | {num(meta['pe_ttm'], 1)} | 市净率 PB | {num(meta['pb'], 2)} |")
        lines.append(f"| ROE | {pct(meta['roe'])} | 毛利率 | {pct(meta['gross_margin'])} |")
        lines.append(f"| 营收增速 | {pct(meta['revenue_growth'], signed=True)} | 净利润增速 | {pct(meta['profit_growth'], signed=True)} |")
        lines.append(f"| 资产负债率 | {pct(meta['debt_ratio'])} | 股息率 | {pct(meta['dividend_yield'], 2)} |")
        lines.append(f"| 近 20 日涨跌 | {pct(snap['return_20d'], signed=True)} | 近 60 日涨跌 | {pct(snap['return_60d'], signed=True)} |")
        lines.append(f"| RSI14 | {num(snap['rsi14'], 1)} | 年化波动率（均值） | {pct(snap['avg_vol20'])} |")
        lines.append(f"| 150 日最大回撤 | {pct(-snap['max_drawdown'])} | Beta（均值） | {num(snap['beta_avg'], 2)} |")
        lines.append("")
        lines.append("## 三、投研分析")
        lines.append("")
        lines.append(research.content)
        lines.append("")
        lines.append("## 四、风险评估")
        lines.append("")
        lines.append(risk.content)
        lines.append("")
        lines.append("## 五、投资策略")
        lines.append("")
        lines.append(strategy.content)
        lines.append("")
        lines.append("## 六、参考资料")
        lines.append("")
        refs = research.sources or []
        if refs:
            for s in refs:
                lines.append(f"- 《{s['title']}》（{s['category']}，相关度 {s['score']:.2f}，片段 {s.get('chunk_id', '')}）")
        else:
            lines.append("- 无（未启用 RAG 或未命中）")
        lines.append("")
        lines.append("---")
        lines.append(DISCLAIMER)
        content = "\n".join(lines)

        return AgentResult(
            agent=self.agent_type,
            name=self.name,
            title=title,
            content=content,
            data={"title": title, "report_date": snap["date"], "research_score": rs, "risk_score": rk, "action": st["action"]},
            steps=[f"汇总 3 个 Agent 结论，生成 {len(content)} 字符的 Markdown 研报", "附参考资料与免责声明"],
            sources=refs,
            tokens=0,
            latency_ms=0.0,
            provider="offline-template",
            confidence=1.0,
        )