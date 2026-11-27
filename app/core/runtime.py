"""Connect the database and status agent for the HTTP service."""

from collections.abc import Callable

from fastapi import Request
from langchain_core.language_models import BaseChatModel
from app.agent import AgentService, make_model
from app.core.preflight import preflight
from app.core.settings import Settings, load_settings
from app.db.connection import Database
from app.db.repository import Repository
from app.rag.embeddings import E5
from app.rag.pipeline import RagPipeline
from app.rag.reranker import Reranker
from app.rag.retriever import Retriever
from app.services.errors import ServiceError


class Runtime:
    def __init__(
        self, settings: Settings | None = None, repo: Repository | None = None,
        embeddings: E5 | None = None, reranker: Reranker | None = None,
        model_factory: Callable[[], BaseChatModel] | None = None,
    ) -> None:
        try:
            self.settings = settings if settings is not None else load_settings()
        except ValueError:
            raise ServiceError("CONFIG_INVALID", "invalid_settings") from None
        self._db = Database(self.settings) if repo is None else None
        self._repo = Repository(self._db) if self._db is not None else repo
        self._model_factory = model_factory
        factory = model_factory or (lambda: make_model(self.settings))
        self.pipeline = RagPipeline(
            self.settings, Retriever(self._repo, embeddings or E5(self.settings)),
            reranker or Reranker(self.settings), factory,
        )
        self.agent = AgentService(self.settings, self._repo, self.pipeline, factory)

    def health(self) -> dict[str, object]:
        state = preflight(self.settings, self._repo)
        if self._model_factory is None and not (self.settings.api_key and self.settings.llm_model):
            raise ServiceError("LLM_UNAVAILABLE", "not_configured")
        return {
            **state, "llm": "configured", "embedding_model": self.settings.embedding_model,
            "reranker_model": self.settings.reranker_model,
        }

    def close(self) -> None:
        if self._db is not None:
            self._db.close()


def get_runtime(request: Request) -> Runtime:
    state = request.app.state
    with state.runtime_lock:
        if state.runtime is None:
            state.runtime = state.runtime_factory()
        return state.runtime
