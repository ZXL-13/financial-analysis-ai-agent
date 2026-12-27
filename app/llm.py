"""LLM 统一调用接口：OpenAI 兼容的 `/chat/completions`（DeepSeek / Qwen / GPT 等）。

设计原则：**本地即可运行，LLM 只做润色**。
- 没有配置 `LLM_API_KEY`：返回 `offline-template` 的确定性模板文本（由 Agent 自己生成），仍然记录 token 估算；
- 配置了 Key：调用大模型对模板文本做润色；任何异常（401 / 超时 / 网络）自动回退模板文本，并在结果里标记 `success=False` 和 `error`。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数：中文约 1 字 ≈ 0.75 token。"""
    return max(1, int(len(text or "") * 0.75))


@dataclass
class LLMResult:
    text: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    success: bool = True
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMClient:
    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.transport = transport

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @property
    def provider(self) -> str:
        return f"openai-compatible:{self.model}" if self.configured else "offline-template"

    def complete(self, system: str, prompt: str) -> LLMResult:
        """调用大模型；未配置返回空文本的 offline 结果；失败返回 success=False。"""
        prompt_tokens = estimate_tokens(system + prompt)
        if not self.configured:
            return LLMResult(
                text="",
                provider="offline-template",
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                latency_ms=0.0,
                success=True,
            )
        t0 = time.perf_counter()
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                resp = client.post(url, json=payload, headers=headers)
            latency = round((time.perf_counter() - t0) * 1000, 2)
            if resp.status_code >= 400:
                return LLMResult(
                    text="",
                    provider=f"openai-compatible:{self.model}",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=0,
                    latency_ms=latency,
                    success=False,
                    error=f"HTTP {resp.status_code}",
                )
            data = resp.json()
            text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "") or ""
            usage = data.get("usage") or {}
            return LLMResult(
                text=text.strip(),
                provider=f"openai-compatible:{self.model}",
                prompt_tokens=int(usage.get("prompt_tokens", prompt_tokens)),
                completion_tokens=int(usage.get("completion_tokens", estimate_tokens(text))),
                latency_ms=latency,
                success=True,
            )
        except Exception as exc:  # 网络/超时/解析异常统一降级
            latency = round((time.perf_counter() - t0) * 1000, 2)
            return LLMResult(
                text="",
                provider=f"openai-compatible:{self.model}",
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                latency_ms=latency,
                success=False,
                error=str(exc)[:200],
            )

    def polish(self, system: str, prompt: str, fallback: str) -> LLMResult:
        """润色：成功且有内容时返回模型文本，否则回退 fallback（仍返回真实 token/耗时）。"""
        res = self.complete(system, prompt)
        if res.success and res.text:
            return res
        if res.success and not res.text:  # 未配置：直接回退模板
            return LLMResult(
                text=fallback,
                provider="offline-template",
                prompt_tokens=res.prompt_tokens,
                completion_tokens=estimate_tokens(fallback),
                latency_ms=res.latency_ms,
                success=True,
            )
        return LLMResult(
            text=fallback,
            provider="offline-fallback",
            prompt_tokens=res.prompt_tokens,
            completion_tokens=estimate_tokens(fallback),
            latency_ms=res.latency_ms,
            success=False,
            error=res.error,
        )