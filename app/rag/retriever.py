"""Retrieve relevant overview vectors and return their source documents."""

from time import perf_counter

from langchain_core.documents import Document

from app.db.repository import Repository
from app.rag.documents import to_document
from app.rag.embeddings import E5
from app.rag.ids import explicit_ids
from app.services.metrics import Meter


class Retriever:
    def __init__(self, repo: Repository, embeddings: E5) -> None:
        self._repo = repo
        self._embeddings = embeddings

    def search(
        self, query: str, category_code: str | None, top_k: int, meter: Meter,
        exact_ids: set[int] | None = None,
    ) -> list[Document]:
        requested_ids = exact_ids if exact_ids is not None else explicit_ids(query)
        vector = self._embeddings.encode(query, meter)
        started = perf_counter()
        if requested_ids:
            rows = [
                row
                for report_id in sorted(requested_ids)
                if 1 <= report_id <= 2**63 - 1
                for row in self._repo.candidates(vector, category_code, top_k, report_id)
            ]
            rows.sort(key=lambda row: (row["distance"], row["report_id"]))
        else:
            rows = self._repo.candidates(vector, category_code, top_k)
        meter.record("vector_search", started)
        return [to_document(row) for row in rows[:top_k]]
