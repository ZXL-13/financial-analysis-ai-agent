"""查询改写：公司别名归一 + 口语化说法扩展为标准金融术语 + 关键词抽取。"""

from __future__ import annotations

from .textutil import tokenize

# 公司别名 → 标准名 + 代码
COMPANY_SYNONYMS: dict[str, list[str]] = {
    "茅台": ["贵州茅台", "600519"],
    "宁王": ["宁德时代", "300750"],
    "catl": ["宁德时代", "300750"],
    "平安": ["中国平安", "601318"],
    "byd": ["比亚迪", "002594"],
    "中芯": ["中芯国际", "688981"],
    "smc": ["中芯国际", "688981"],
    "招行": ["招商银行", "600036"],
}

# 口语/简称 → 标准术语（扩展进检索 query，缓解词汇鸿沟）
CONCEPT_EXPANSIONS: list[tuple[tuple[str, ...], str]] = [
    (("贵不贵", "便宜吗", "贵吗", "估值高", "估值低"), "估值 市盈率 PE PB 历史区间"),
    (("能不能买", "能买吗", "可以买吗", "值得买", "要不要买", "该买"), "投资策略 风险评级 仓位 买入区间 止损"),
    (("风险大", "危险", "安全吗", "稳不稳", "稳健", "波动大"), "风险 波动率 最大回撤 Beta 风险等级"),
    (("赚钱吗", "盈利", "利润", "业绩"), "营业收入 净利润 营收增速 净利润增速 毛利率 ROE"),
    (("分红", "派息"), "股息率 分红率 现金分红"),
    (("超买", "超卖", "技术面", "K线", "走势"), "移动平均线 MA20 MA60 RSI 技术分析 多头排列 空头排列"),
    (("财报", "财务"), "营业收入 净利润 毛利率 ROE 资产负债率 市盈率"),
    (("交易规则", "手续费", "交易费用", "几点"), "T+1 涨跌停 交易时间 佣金 印花税 过户费"),
    (("违法", "违规", "坐牢", "证券法"), "内幕交易 操纵市场 信息披露 证券法 法律责任"),
    (("怎么买", "开户", "权限", "门槛"), "投资者适当性 科创板 创业板 交易权限 资产要求"),
]

# 金融术语词表（用于关键词抽取）
FA_TERMS: list[str] = [
    "市盈率", "市净率", "ROE", "毛利率", "营收增速", "净利润增速", "资产负债率", "股息率", "PEG", "DCF",
    "波动率", "最大回撤", "Beta", "夏普比率", "RSI", "MA5", "MA20", "MA60", "MACD", "布林带", "成交量",
    "内幕交易", "操纵市场", "信息披露", "证券法", "投资者适当性", "科创板", "创业板", "涨跌停", "T+1",
    "印花税", "佣金", "过户费", "白酒", "动力电池", "保险", "新能源车", "半导体", "银行", "储能",
    "估值", "风险", "仓位", "止损", "止盈", "分批建仓", "研报", "基本面", "技术面", "免责声明",
]


class QueryRewriter:
    def rewrite(self, query: str) -> dict:
        original = (query or "").strip()
        low = original.lower()
        expansions: list[str] = []
        keywords: list[str] = []

        for alias, std in COMPANY_SYNONYMS.items():
            if alias in low:
                expansions.extend(std)

        for triggers, expansion in CONCEPT_EXPANSIONS:
            if any(t in original for t in triggers):
                expansions.append(expansion)

        for term in FA_TERMS:
            if term.lower() in low:
                keywords.append(term)

        # 补充：英文/数字词（代码、T+1 等）
        for tok in tokenize(original):
            if tok.isascii() and tok not in [k.lower() for k in keywords]:
                keywords.append(tok.upper() if tok.isalpha() else tok)

        # 去重保序
        seen: set[str] = set()
        exp_clean: list[str] = []
        for e in expansions:
            for part in e.split():
                if part not in seen:
                    seen.add(part)
                    exp_clean.append(part)

        rewritten = original + (" " + " ".join(exp_clean) if exp_clean else "")
        return {
            "original": original,
            "rewritten": rewritten.strip(),
            "keywords": keywords,
            "expansions": exp_clean,
        }