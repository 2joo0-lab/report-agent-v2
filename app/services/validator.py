"""Validate structured report answers and their citations."""

import json
import re
from collections.abc import Mapping

from langchain_core.messages import BaseMessage
from pydantic import ValidationError

from app.rag.ids import explicit_ids
from app.schemas.agent import AskResponse, ModelAnswer, RagResult, StatusResult, Validation
from app.services.errors import ServiceError


def parse_answer(message: BaseMessage | str) -> ModelAnswer:
    content = message if isinstance(message, str) else message.content
    if not isinstance(content, str):
        raise ServiceError("OUTPUT_CONTRACT_ERROR", "invalid_answer_json")
    try:
        return ModelAnswer.model_validate_json(content)
    except ValidationError:
        raise ServiceError("OUTPUT_CONTRACT_ERROR", "invalid_answer_json") from None


def citation_ids(answer: ModelAnswer, allowed: Mapping[str, object]) -> bool:
    inline_ids = set(re.findall(r"\[(RPT-[0-9]+)\]", answer.answer))
    declared_ids = set(answer.source_ids)
    return inline_ids == declared_ids and declared_ids <= allowed.keys()


def check_tool_output(name: str, data: dict) -> dict:
    try:
        if name == "lookup_status":
            result = StatusResult.model_validate(data)
            fields = (result.category_code, result.index_status, result.revision, result.embedding_fresh)
            if result.status == "found" and any(value is None for value in fields):
                raise ValueError
            return result.model_dump(exclude_none=True)
        if name == "rag_search":
            result = RagResult.model_validate(data)
            if (result.status == "found") != bool(result.sources):
                raise ValueError
            return result.model_dump()
    except (ValidationError, ValueError):
        raise ServiceError("TOOL_CONTRACT_ERROR", "invalid_tool_result") from None
    raise ServiceError("TOOL_CONTRACT_ERROR", "unknown_tool")


def trace_from_messages(messages: list, ledger: dict) -> tuple[list[dict], list[dict]]:
    pending = {}
    traces, observed = [], []
    seen = set()
    for message in messages:
        if message.type == "ai":
            for call in getattr(message, "tool_calls", []):
                if call["id"] in seen:
                    raise ServiceError("TOOL_CONTRACT_ERROR", "duplicate_tool_call_id")
                seen.add(call["id"])
                pending[call["id"]] = call
        elif message.type == "tool":
            call_id = message.tool_call_id
            call = pending.pop(call_id, None)
            entry = ledger.get(call_id)
            if call is None or message.name != call["name"]:
                raise ServiceError("TOOL_CONTRACT_ERROR", "unpaired_tool_message")
            if getattr(message, "status", None) == "error" and entry is None:
                continue
            try:
                data = json.loads(message.content)
            except (ValueError, TypeError):
                raise ServiceError("TOOL_CONTRACT_ERROR", "invalid_tool_message") from None
            if entry is None or entry["name"] != message.name or data != entry["result"]:
                raise ServiceError("TOOL_CONTRACT_ERROR", "unverified_tool_message")
            data = check_tool_output(message.name, data)
            report_id = call.get("args", {}).get("report_id")
            if message.name == "lookup_status" and report_id is not None and report_id != data["report_id"]:
                raise ServiceError("TOOL_CONTRACT_ERROR", "wrong_report_id")
            traces.append({"tool_call_id": call_id, "tool": message.name, "status": data["status"]})
            observed.append(entry)
    if pending or {trace["tool_call_id"] for trace in traces} != ledger.keys():
        raise ServiceError("TOOL_CONTRACT_ERROR", "missing_tool_message")
    return traces, observed


def finalize(
    request_id: str, question: str, answer: ModelAnswer, traces: list[dict],
    observed: list[dict], latency_ms: float, category: str | None = None,
) -> dict:
    wants_status = bool(re.search(r"인덱싱|인덱스|상태|리비전|\b(?:status|revision|indexing)\b", question, re.I))
    wants_content = not wants_status or bool(
        re.search(r"내용|요약|근거|핵심|검색|\b(?:summary|summarize|content|evidence)\b", question, re.I)
    )
    required = set()
    if wants_status:
        required.add("lookup_status")
    if wants_content:
        required.add("rag_search")

    ids = explicit_ids(question)
    allowed, statuses = {}, {}
    completed = set()
    executed = set()
    for entry in observed:
        name = entry["name"]
        result = check_tool_output(name, entry["result"])
        if result["status"] in ("found", "not_found"):
            executed.add(name)
        if name == "lookup_status":
            if ids and result["report_id"] not in ids:
                raise ServiceError("TOOL_CONTRACT_ERROR", "wrong_report_id")
            statuses[result["report_id"]] = result
        elif result["status"] == "found":
            for source in result["sources"]:
                if (ids and source["report_id"] not in ids) or (
                    category and source["category_code"] != category
                ):
                    raise ServiceError("TOOL_CONTRACT_ERROR", "source_outside_request_scope")
                allowed[source["source_id"]] = source

    if not citation_ids(answer, allowed):
        raise ServiceError("OUTPUT_CONTRACT_ERROR", "invalid_final_citation")
    cited_ids = {allowed[source_id]["report_id"] for source_id in answer.source_ids}
    if cited_ids and ids <= cited_ids:
        completed.add("rag_search")
    found_ids = {rid for rid, result in statuses.items() if result["status"] == "found"}
    if found_ids and ids <= found_ids:
        completed.add("lookup_status")

    if answer.status == "completed" and required <= completed:
        status = "completed"
    elif required <= executed and not (required & completed) and not allowed and not found_ids:
        status = "insufficient_evidence"
    else:
        status = "incomplete"

    parts = [answer.answer] if answer.source_ids else []
    if wants_status:
        for rid, result in statuses.items():
            if result["status"] == "found":
                parts.append(
                    f"보고서 {rid}: index_status={result['index_status']}, "
                    f"revision={result['revision']}, embedding_fresh={result['embedding_fresh']}"
                )
            elif result["status"] == "not_found":
                parts.append(f"보고서 {rid}을 찾을 수 없습니다.")
    default = "관련 보고서 근거가 없습니다." if status == "insufficient_evidence" else "요청을 완료하지 못했습니다."
    return AskResponse(
        request_id=request_id, status=status, answer="\n".join(parts) or default,
        sources=[allowed[key] for key in dict.fromkeys(answer.source_ids)],
        tool_trace=traces,
        validation=Validation(citations_match_context=True, required_tools_observed=required <= executed),
        latency_ms=latency_ms,
    ).model_dump()
