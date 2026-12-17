import os
import secrets
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from guardmyteen_ai.contracts import AnalysisRequest, AnalysisResponse
from guardmyteen_ai.engine import AnalysisEngine
from guardmyteen_ai.providers.openai import OpenAIProvider, ProviderError


def create_app(engine: AnalysisEngine | None = None, token: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.token = token or os.environ.get("AI_SERVICE_TOKEN")
        if not app.state.token:
            raise RuntimeError("AI_SERVICE_TOKEN is required")
        if engine is not None:
            app.state.engine = engine
            yield
            return
        timeout = float(os.environ.get("AI_TIMEOUT_SECONDS", "60"))
        async with httpx.AsyncClient(timeout=timeout) as client:
            provider = OpenAIProvider(client, api_key=os.environ["OPENAI_API_KEY"],
                                      model=os.environ["OPENAI_MODEL"])
            app.state.engine = AnalysisEngine(provider,
                max_concurrency=int(os.environ.get("AI_MAX_CONCURRENCY", "8")),
                timeout=timeout)
            yield

    app = FastAPI(title="GuardMyTeen AI", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # FastAPI's default validation response can echo sensitive message text.
        return JSONResponse(status_code=422, content={"detail": "Invalid analysis request"})

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/analyze", response_model=AnalysisResponse)
    async def analyze(payload: AnalysisRequest, request: Request,
                      authorization: str = Header(default="")):
        expected = "Bearer " + request.app.state.token
        if not secrets.compare_digest(authorization.encode(), expected.encode()):
            raise HTTPException(401, "Unauthorized")
        try:
            return await request.app.state.engine.analyze(payload)
        except ProviderError:
            raise HTTPException(502, "Analysis unavailable") from None

    return app


app = create_app()
