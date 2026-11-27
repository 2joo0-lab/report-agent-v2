"""Define service errors and their shared HTTP response format."""

from typing import Literal

from fastapi.responses import JSONResponse


ErrorCode = Literal[
    "NOT_IMPLEMENTED", "VALIDATION_ERROR", "DB_UNAVAILABLE",
    "GPU_UNAVAILABLE", "EMBEDDING_UNAVAILABLE", "EXECUTION_LIMIT", "TOOL_CONTRACT_ERROR",
    "OUTPUT_CONTRACT_ERROR", "CONFIG_INVALID", "LLM_UNAVAILABLE", "LLM_TIMEOUT", "RERANKER_UNAVAILABLE",
]
ERRORS = {
    "NOT_IMPLEMENTED": (500, "서비스가 아직 준비되지 않았습니다."),
    "VALIDATION_ERROR": (422, "요청 형식과 입력값을 확인하세요."),
    "DB_UNAVAILABLE": (503, "보고서 DB를 사용할 수 없습니다."),
    "GPU_UNAVAILABLE": (503, "CUDA GPU를 사용할 수 없습니다."),
    "EMBEDDING_UNAVAILABLE": (503, "검색에 사용할 수 있는 임베딩이 없습니다."),
    "EXECUTION_LIMIT": (503, "요청의 실행 한도를 초과했습니다."),
    "TOOL_CONTRACT_ERROR": (500, "도구 응답 형식이 올바르지 않습니다."),
    "OUTPUT_CONTRACT_ERROR": (500, "모델 응답 형식이 올바르지 않습니다."),
    "CONFIG_INVALID": (503, "서비스 설정을 확인하세요."),
    "LLM_UNAVAILABLE": (503, "언어 모델을 사용할 수 없습니다."),
    "LLM_TIMEOUT": (504, "언어 모델 응답 시간이 초과됐습니다."),
    "RERANKER_UNAVAILABLE": (503, "보고서 재정렬 모델을 사용할 수 없습니다."),
}


class ServiceError(Exception):
    def __init__(self, code: ErrorCode, reason: str | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.reason = reason
        self.http_status = ERRORS[code][0]

    def envelope(self) -> dict:
        return _envelope(self.code, self.reason)


def llm_error(error: Exception) -> ServiceError:
    from openai import APITimeoutError

    if isinstance(error, (TimeoutError, APITimeoutError)):
        return ServiceError("LLM_TIMEOUT", "provider_timeout")
    reason = "provider_rate_limit" if getattr(error, "status_code", None) == 429 else "provider_request_failed"
    return ServiceError("LLM_UNAVAILABLE", reason)


def _envelope(code: ErrorCode, reason: str | None) -> dict:
    details = {} if reason is None else {"reason": reason, "retryable": False}
    return {"error": {"code": code, "message": ERRORS[code][1], "details": details}}


def error_response(
    code: ErrorCode, *, reason: str | None = None
) -> JSONResponse:
    return JSONResponse(status_code=ERRORS[code][0], content=_envelope(code, reason))
