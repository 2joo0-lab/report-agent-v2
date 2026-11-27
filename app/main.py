"""FastAPI entry point for the Report Agent."""

from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.agent import router
from app.core.runtime import Runtime, get_runtime
from app.services.errors import ServiceError, error_response


def create_app(runtime_factory=Runtime) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            if app.state.runtime is not None:
                app.state.runtime.close()
                app.state.runtime = None

    app = FastAPI(title="AI Technical Report Agent", lifespan=lifespan)
    app.state.runtime = None
    app.state.runtime_factory = runtime_factory
    app.state.runtime_lock = Lock()
    app.include_router(router)

    @app.exception_handler(ServiceError)
    async def handle_service_error(_: Request, error: ServiceError) -> JSONResponse:
        return error_response(error.code, reason=error.reason)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _: Request, error: RequestValidationError
    ) -> JSONResponse:
        return error_response("VALIDATION_ERROR")

    @app.get("/health")
    def health(request: Request) -> dict[str, object]:
        return get_runtime(request).health()

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
