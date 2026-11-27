"""Read and validate configuration for the Report Agent."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


@dataclass(frozen=True)
class Settings:
    database_url: URL = field(repr=False)
    api_key: str = field(default="", repr=False)
    llm_model: str = ""
    max_tool_calls: int = 4
    embedding_model: str = EMBEDDING_MODEL
    retrieve_k: int = 8
    reranker_model: str = RERANKER_MODEL
    rerank_batch_size: int = 2
    rerank_max_length: int = 512
    context_k: int = 3
    context_chars: int = 9000
    max_model_calls: int = 14
    llm_timeout_seconds: int = 30


def _positive_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        raise ValueError(f"{name}은 양의 정수여야 합니다.") from None
    if value < 1:
        raise ValueError(f"{name}은 양의 정수여야 합니다.")
    return value


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise ValueError("DATABASE_URL을 .env에 설정하세요.")

    try:
        url = make_url(database_url)
    except (ArgumentError, ValueError):
        raise ValueError("DATABASE_URL의 연결 주소 형식을 확인하세요.") from None

    if url.drivername != "postgresql+psycopg":
        raise ValueError("DATABASE_URL은 postgresql+psycopg://로 시작해야 합니다.")
    if url.database != "report_agent_lab":
        raise ValueError("DATABASE_URL의 DB 이름은 report_agent_lab이어야 합니다.")

    max_tool_calls = _positive_int("MAX_TOOL_CALLS", 4)

    embedding_model = os.getenv("EMBEDDING_MODEL", EMBEDDING_MODEL).strip()
    if embedding_model != EMBEDDING_MODEL:
        raise ValueError("EMBEDDING_MODEL은 기존 DB의 multilingual-e5-small 모델과 일치해야 합니다.")

    try:
        retrieve_k = int(os.getenv("RETRIEVE_K", "8"))
    except ValueError:
        raise ValueError("RETRIEVE_K는 1~30 사이의 정수여야 합니다.") from None
    if not 1 <= retrieve_k <= 30:
        raise ValueError("RETRIEVE_K는 1~30 사이의 정수여야 합니다.")

    context_k = _positive_int("CONTEXT_K", 3)
    if context_k > min(retrieve_k, 5):
        raise ValueError("CONTEXT_K는 RETRIEVE_K 이하이며 최대 5여야 합니다.")
    context_chars = _positive_int("CONTEXT_CHARS", 9000)
    if context_chars < 2:
        raise ValueError("CONTEXT_CHARS는 2 이상이어야 합니다.")

    reranker_model = os.getenv("RERANKER_MODEL", RERANKER_MODEL).strip()
    if reranker_model != RERANKER_MODEL:
        raise ValueError("RERANKER_MODEL은 BAAI/bge-reranker-v2-m3이어야 합니다.")

    return Settings(
        database_url=url,
        max_tool_calls=max_tool_calls,
        api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "").strip(),
        embedding_model=embedding_model,
        retrieve_k=retrieve_k,
        reranker_model=reranker_model,
        rerank_batch_size=_positive_int("RERANK_BATCH_SIZE", 2),
        rerank_max_length=_positive_int("RERANK_MAX_LENGTH", 512),
        context_k=context_k,
        context_chars=context_chars,
        max_model_calls=_positive_int("MAX_MODEL_CALLS", 14),
        llm_timeout_seconds=_positive_int("LLM_TIMEOUT_SECONDS", 30),
    )
