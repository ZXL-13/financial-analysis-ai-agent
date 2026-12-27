import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.chat import ChatService  # noqa: E402
from app.llm import LLMClient  # noqa: E402


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test_financial.db"


@pytest.fixture
def service(db_path):
    svc = ChatService(db_path=db_path, llm=LLMClient())  # 离线 LLM，不读 .env
    yield svc
    svc.close()