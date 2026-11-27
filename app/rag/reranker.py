"""Score the retrieved documents on CUDA without changing the candidate set."""

from math import isfinite
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING

from langchain_core.documents import Document

from app.core.preflight import require_cuda
from app.core.settings import Settings
from app.services.errors import ServiceError
from app.services.metrics import Meter

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = Lock()
        self.model: CrossEncoder | None = None

    def rank(self, query: str, docs: list[Document], meter: Meter) -> list[Document]:
        if not docs:
            return []

        device = require_cuda()
        pairs = [(query, f"{doc.metadata['title']}\n{doc.metadata['overview']}") for doc in docs]
        try:
            with self._lock:
                if self.model is None:
                    from sentence_transformers import CrossEncoder

                    started = perf_counter()
                    self.model = CrossEncoder(
                        self._settings.reranker_model,
                        device=device,
                        max_length=self._settings.rerank_max_length,
                    )
                    meter.record("reranker_model_load", started)
                if str(self.model.model.device) != device:
                    raise ServiceError("GPU_UNAVAILABLE", "reranker_device_mismatch")

                started = perf_counter()
                scores = self.model.predict(
                    pairs,
                    batch_size=self._settings.rerank_batch_size,
                    show_progress_bar=False,
                )
                scores = [float(score) for score in scores]
                meter.record("cross_encoder_rerank", started)
        except ServiceError:
            raise
        except Exception as error:
            reason = "gpu_oom" if type(error).__name__ == "OutOfMemoryError" else "model_error"
            raise ServiceError("RERANKER_UNAVAILABLE", reason) from None

        if len(scores) != len(docs) or not all(isfinite(score) for score in scores):
            raise ServiceError("RERANKER_UNAVAILABLE", "invalid_score")

        ordered = sorted(
            zip(docs, scores, strict=True),
            key=lambda pair: (-pair[1], pair[0].metadata["report_id"]),
        )
        return [
            doc.model_copy(update={"metadata": {**doc.metadata, "reranker_score": score}})
            for doc, score in ordered
        ]
