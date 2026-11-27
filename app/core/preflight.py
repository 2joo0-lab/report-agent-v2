"""Check the database and CUDA prerequisites before model execution."""

from typing import get_args

from sqlalchemy.exc import SQLAlchemyError

from app.core.settings import Settings
from app.db.repository import Repository
from app.schemas.agent import Category
from app.services.errors import ServiceError


def require_cuda() -> str:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise ServiceError("GPU_UNAVAILABLE", "cuda_unavailable")
    return "cuda:0"


def preflight(settings: Settings, repo: Repository) -> dict[str, object]:
    try:
        state = repo.preflight()
    except SQLAlchemyError:
        raise ServiceError("DB_UNAVAILABLE", "database_check_failed") from None

    if (
        state["database"] != settings.database_url.database
        or not state["pgvector"]
        or state["categories"] != sorted(get_args(Category))
    ):
        raise ServiceError("DB_UNAVAILABLE", "database_contract_mismatch")
    if not state["eligible_vectors"]:
        raise ServiceError("EMBEDDING_UNAVAILABLE", "no_eligible_vectors")

    return {**state, "db": "ready", "gpu": require_cuda(), "llm_live_verified": False}
