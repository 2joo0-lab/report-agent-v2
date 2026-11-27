"""Encode search queries with the same E5 model used by PostgreSQL."""

from math import isfinite
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING

from app.core.preflight import require_cuda
from app.core.settings import Settings
from app.services.errors import ServiceError
from app.services.metrics import Meter

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class E5:
    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.embedding_model
        self._lock = Lock()
        self.model: SentenceTransformer | None = None

    def encode(self, query: str, meter: Meter) -> list[float]:
        device = require_cuda()
        try:
            with self._lock:
                if self.model is None:
                    from sentence_transformers import SentenceTransformer

                    started = perf_counter()
                    self.model = SentenceTransformer(self._model_name, device=device)
                    meter.record("embedding_model_load", started)
                if str(self.model.device) != device:
                    raise ServiceError("GPU_UNAVAILABLE", "embedding_device_mismatch")

                started = perf_counter()
                vector = self.model.encode(
                    f"query: {query}", normalize_embeddings=True, convert_to_numpy=True
                ).tolist()
                meter.record("query_embedding", started)
        except ServiceError:
            raise
        except Exception as error:
            reason = "gpu_oom" if type(error).__name__ == "OutOfMemoryError" else "model_error"
            raise ServiceError("EMBEDDING_UNAVAILABLE", reason) from None

        if len(vector) != 384 or not all(isfinite(value) for value in vector):
            raise ServiceError("EMBEDDING_UNAVAILABLE", "invalid_vector")
        if abs(sum(value * value for value in vector) - 1.0) > 0.01:
            raise ServiceError("EMBEDDING_UNAVAILABLE", "invalid_vector_norm")
        return vector
