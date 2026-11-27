"""Validate the request, response, and tool contracts for the agent."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints


Category = Literal[
    "EXPERIMENT", "DAILY_WORK", "RESEARCH_PLAN", "DATA_PROCESSING", "PROMPT", "MEETING"
]
Status = Literal["completed", "insufficient_evidence", "incomplete"]
ToolStatus = Literal["found", "not_found", "error"]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=1000)]
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
ReportId = Annotated[StrictInt, Field(ge=1, le=2**63 - 1)]
K = Annotated[StrictInt, Field(ge=1, le=5)]
Revision = Annotated[StrictInt, Field(ge=1)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class AskRequest(Contract):
    question: Question
    category_code: Category | None = None


class DebugRequest(Contract):
    query: Query
    category_code: Category | None = None
    top_k: Annotated[StrictInt, Field(ge=1, le=30)] = 8


class Source(Contract):
    source_id: str
    report_id: ReportId
    title: str
    category_code: Category
    revision: Revision


class Trace(Contract):
    tool_call_id: str
    tool: Literal["rag_search", "lookup_status"]
    status: ToolStatus


class Validation(Contract):
    citations_match_context: bool
    required_tools_observed: bool


class AskResponse(Contract):
    request_id: str
    status: Status
    answer: str
    sources: list[Source]
    tool_trace: list[Trace]
    validation: Validation
    latency_ms: float


class StatusResult(Contract):
    status: ToolStatus
    report_id: ReportId
    category_code: Category | None = None
    index_status: Literal["pending", "ready", "failed"] | None = None
    revision: Revision | None = None
    embedding_fresh: bool | None = None


class RagResult(Contract):
    status: ToolStatus
    query: Query
    answer: str
    sources: list[Source]


class ModelAnswer(Contract):
    status: Status
    answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)]
    source_ids: list[str]
