"""Expose the report status query as a LangChain tool."""

import json
from typing import Annotated

from langchain.tools import tool
from langchain_core.tools import BaseTool, InjectedToolCallId, ToolException
from pydantic import ValidationError

from app.db.repository import Repository
from app.rag.ids import explicit_ids
from app.schemas.agent import ReportId, StatusResult
from app.services.errors import ServiceError
from app.services.metrics import Meter


def make_db_tool(repo: Repository, question: str, meter: Meter) -> BaseTool:
    requested_ids = explicit_ids(question)

    @tool
    def lookup_status(
        report_id: ReportId, tool_call_id: Annotated[str, InjectedToolCallId]
    ) -> str:
        """보고서 ID로 현재 인덱싱 상태, 리비전, 임베딩 최신 여부를 조회한다."""
        meter.reserve_tool()
        if requested_ids and report_id not in requested_ids:
            raise ToolException("invalid_input")

        try:
            result = StatusResult.model_validate(repo.lookup(report_id))
        except ValidationError:
            raise ServiceError("TOOL_CONTRACT_ERROR", "invalid_status_result") from None
        if result.report_id != report_id:
            raise ServiceError("TOOL_CONTRACT_ERROR", "wrong_report_id")

        data = result.model_dump(exclude_none=True)
        meter.save_tool(tool_call_id, "lookup_status", data, {"report_id": report_id})
        return json.dumps(data, ensure_ascii=False)

    lookup_status.handle_tool_error = True
    lookup_status.handle_validation_error = "invalid_input"
    return lookup_status
