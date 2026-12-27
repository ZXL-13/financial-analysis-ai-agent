"""应用配置：环境变量 + 极简 .env 读取（不依赖 python-dotenv）。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path | None = None) -> None:
    """把 .env 里的 KEY=VALUE 写进 os.environ（不覆盖已有变量）。"""
    env_path = path or ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class Settings:
    app_name: str = "Financial Analysis AI Agent"
    version: str = "0.1.0"

    # LLM（OpenAI 兼容接口，可选；不配则全程走离线模板）
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_timeout: float = 30.0

    # 存储
    db_path: str = str(ROOT / "data" / "financial.db")

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            llm_api_key=os.environ.get("LLM_API_KEY", ""),
            llm_base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"),
            llm_model=os.environ.get("LLM_MODEL", "deepseek-chat"),
            db_path=os.environ.get("FINANCIAL_DB_PATH", str(ROOT / "data" / "financial.db")),
        )