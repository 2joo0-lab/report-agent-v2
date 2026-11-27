"""Track tool attempts and results for one request."""

from threading import Lock
from time import perf_counter
from typing import Literal

from app.core.settings import Settings
from app.services.errors import ServiceError


class Meter:
    def __init__(self, settings: Settings) -> None:
        self._started = perf_counter()
        self._timings: dict[str, float] = {}
        self._max_tool_calls = settings.max_tool_calls
        self._max_model_calls = settings.max_model_calls
        self._tool_calls = 0
        self.model_calls = 0
        self._lock = Lock()
        self.ledger: dict[str, dict[str, object]] = {}

    def record(self, stage: str, started: float) -> None:
        elapsed_ms = (perf_counter() - started) * 1000
        with self._lock:
            self._timings[stage] = self._timings.get(stage, 0.0) + elapsed_ms

    def summary(self) -> dict[str, object]:
        with self._lock:
            return {
                "latency_ms": round((perf_counter() - self._started) * 1000, 3),
                "tool_calls": self._tool_calls,
                "model_calls": self.model_calls,
                "timings_ms": {stage: round(ms, 3) for stage, ms in self._timings.items()},
            }

    def reserve_tool(self) -> None:
        with self._lock:
            if self._tool_calls >= self._max_tool_calls:
                raise ServiceError("EXECUTION_LIMIT", "tool_call_limit")
            self._tool_calls += 1

    def reserve_model(self) -> None:
        with self._lock:
            if self.model_calls >= self._max_model_calls:
                raise ServiceError("EXECUTION_LIMIT", "model_call_limit")
            self.model_calls += 1

    def reserve(self, kind: Literal["tool", "model"]) -> None:
        if kind == "tool":
            self.reserve_tool()
        else:
            self.reserve_model()

    def save_tool(
        self, call_id: str, tool: str, result: dict[str, object], args: dict[str, object]
    ) -> None:
        with self._lock:
            if call_id in self.ledger:
                raise ServiceError("TOOL_CONTRACT_ERROR", "duplicate_tool_call_id")
            self.ledger[call_id] = {"name": tool, "result": result, "args": args}
