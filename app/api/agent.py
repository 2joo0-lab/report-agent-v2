"""HTTP routes for the Report Agent."""

from uuid import uuid4

from fastapi import APIRouter, Request
from openai import APIError

from app.core.runtime import get_runtime
from app.schemas.agent import AskRequest, AskResponse
from app.services.errors import llm_error
from app.services.metrics import Meter


router = APIRouter(prefix="/api/v1/agent", tags=["agent"])


@router.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> dict[str, object]:
    runtime = get_runtime(request)
    runtime.health()
    try:
        return runtime.agent.ask(uuid4().hex, payload, Meter(runtime.settings))
    except APIError as error:
        raise llm_error(error) from None
