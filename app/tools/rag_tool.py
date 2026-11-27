"""Expose report evidence retrieval as a LangChain tool."""

import json
from typing import Annotated

from langchain.tools import tool
from langchain_core.tools import BaseTool, InjectedToolCallId, ToolException
from pydantic import ValidationError

from app.core.settings import Settings
from app.rag.ids import explicit_ids
from app.rag.pipeline import RagPipeline
from app.schemas.agent import Category, K, Query, RagResult
from app.services.errors import ServiceError
from app.services.metrics import Meter


def make_rag_tool(
    pipeline: RagPipeline, settings: Settings, question: str,
    category: Category | None, meter: Meter,
) -> BaseTool:
    requested_ids = explicit_ids(question)

    @tool
    def rag_search(
        query: Query, tool_call_id: Annotated[str, InjectedToolCallId],
        category_code: Category | None = None, k: K = 3,
    ) -> str:
        """보고서 원문에서 기술적 내용, 요약, 근거를 검색하고 출처를 반환한다."""
        meter.reserve_tool()
        if category is not None and category_code not in (None, category):
            raise ToolException("invalid_category")
        if requested_ids and not explicit_ids(query) <= requested_ids:
            raise ToolException("invalid_report_id")

        effective_category = category if category is not None else category_code
        effective_k = min(k, settings.context_k)
        try:
            result = RagResult.model_validate(
                pipeline.run(question, query, effective_category, effective_k, meter)
            )
        except ValidationError:
            raise ServiceError("TOOL_CONTRACT_ERROR", "invalid_rag_result") from None
        if result.query != query or (result.status == "found") != bool(result.sources):
            raise ServiceError("TOOL_CONTRACT_ERROR", "inconsistent_rag_result")

        data = result.model_dump()
        meter.save_tool(
            tool_call_id, "rag_search", data,
            {"query": query, "category_code": effective_category, "k": effective_k},
        )
        return json.dumps(data, ensure_ascii=False)

    rag_search.handle_tool_error = True
    rag_search.handle_validation_error = "invalid_input"
    return rag_search
