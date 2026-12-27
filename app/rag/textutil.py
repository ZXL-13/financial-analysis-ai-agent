"""轻量中文分词：CJK 字符二元组（bigram）+ 英文/数字词，供稀疏与稠密检索共用。"""

from __future__ import annotations

import re

_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*|\d{4,}")
_STOP_BIGRAMS = {
    "什么", "怎么", "如何", "可以", "一下", "这个", "那个", "是否", "有没", "没有", "哪些",
    "哪个", "多少", "我们", "你们", "请问", "的是", "是不", "不是", "一个", "以及", "或者",
    "如果", "因为", "所以", "但是", "还是", "就是", "有哪", "吗？",
}


def tokenize(text: str) -> list[str]:
    text = (text or "").lower()
    tokens: list[str] = []
    for run in _CJK_RUN.findall(text):
        if len(run) == 1:
            tokens.append(run)
            continue
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in _STOP_BIGRAMS:
                tokens.append(bg)
    for word in _ASCII_WORD.findall(text):
        tokens.append(word.lower())
    return tokens