import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import hashlib
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from dotenv import load_dotenv
import jwt
from jwt import PyJWKClient
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.backend import (
    close_checkpointer,
    get_travel_status,
    init_checkpointer,
    is_database_ready,
    resume_travel_agent,
    resume_travel_clarification,
    resume_travel_selection,
    run_travel_agent,
)
from src.database import get_pool
from src.repositories import persist_approval_record, persist_trip_snapshot

# This is kept from the original project to allow the existing synchronous
# agent functions to call async MCP helpers inside FastAPI.
import nest_asyncio

nest_asyncio.apply()

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger("tripmate.api")

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")
SUPABASE_JWT_SECRET = os.getenv("SUPABASE_JWT_SECRET", "")
AUTH_ENABLED = bool(SUPABASE_URL and SUPABASE_ANON_KEY)
REQUIRE_AUTH = os.getenv("REQUIRE_AUTH", "false").strip().lower() in {"1", "true", "yes"}
if REQUIRE_AUTH and not AUTH_ENABLED:
    raise RuntimeError("REQUIRE_AUTH is enabled, but SUPABASE_URL or SUPABASE_ANON_KEY is missing.")
if not AUTH_ENABLED:
    logger.warning("Supabase auth is disabled (missing SUPABASE_URL or SUPABASE_ANON_KEY); API routes are unauthenticated.")

RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "30"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
_rate_limit_lock = threading.Lock()
_rate_limit_buckets: dict[str, deque[float]] = defaultdict(deque)


def _enforce_rate_limit(request: Request, user_id: str | None) -> None:
    if RATE_LIMIT_REQUESTS <= 0:
        return
    client_host = request.client.host if request.client else "unknown"
    key = f"user:{user_id}" if user_id else f"ip:{client_host}"
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS
    with _rate_limit_lock:
        bucket = _rate_limit_buckets[key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait before sending more requests.",
            )
        bucket.append(now)

_jwk_client: PyJWKClient | None = (
    PyJWKClient(f"{SUPABASE_URL}/auth/v1/.well-known/jwks.json", cache_keys=True)
    if SUPABASE_URL
    else None
)


def _user_thread_prefix(user_id: str) -> str:
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:12]
    return f"u_{digest}_"


def _verify_supabase_token(token: str) -> str:
    """Verify a Supabase access JWT via JWKS (ES256/RS256) or HS256 secret and return user_id."""
    issuer = f"{SUPABASE_URL}/auth/v1"
    header = jwt.get_unverified_header(token)
    alg = header.get("alg", "")

    if alg in {"ES256", "RS256"} and _jwk_client is not None:
        signing_key = _jwk_client.get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=[alg],
            audience="authenticated",
            issuer=issuer,
        )
    elif alg == "HS256" and SUPABASE_JWT_SECRET:
        claims = jwt.decode(
            token,
            SUPABASE_JWT_SECRET,
            algorithms=["HS256"],
            audience="authenticated",
            issuer=issuer,
        )
    else:
        raise jwt.InvalidTokenError("Unsupported JWT algorithm or missing verification key.")

    user_id = claims.get("sub")
    if not user_id:
        raise jwt.InvalidTokenError("Token missing subject claim.")
    return str(user_id)


async def require_user_if_enabled(
    authorization: str | None = Header(default=None),
) -> str | None:
    """Enforce Supabase JWT authentication on API routes when Supabase Auth is configured."""
    if not AUTH_ENABLED:
        return None

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please sign in.",
        )

    token = authorization.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Empty bearer token.")

    try:
        return _verify_supabase_token(token)
    except Exception as exc:
        logger.warning("JWT verification failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired session token. Please sign in again.",
        ) from exc


def _resolve_thread_id(requested_thread_id: str | None, user_id: str | None) -> str:
    """Bind thread_id to the authenticated user when Supabase Auth is enabled."""
    if not user_id:
        return requested_thread_id or f"user_{uuid.uuid4().hex}"

    prefix = _user_thread_prefix(user_id)
    if requested_thread_id:
        if not requested_thread_id.startswith(prefix):
            raise HTTPException(
                status_code=403,
                detail="You do not have access to this travel thread.",
            )
        return requested_thread_id
    return f"{prefix}{uuid.uuid4().hex[:24]}"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        init_checkpointer()
        logger.info("PostgreSQL checkpointer initialized.")
    except Exception as exc:
        logger.warning("Startup DB check failed: %s", type(exc).__name__)
    yield
    close_checkpointer()
    logger.info("PostgreSQL checkpointer closed.")


app = FastAPI(
    title="TripMate AI",
    description=(
        "LangGraph Multi-Agent Travel Planner with Supervisor, Guardrails, "
        "Human-in-the-Loop, and FastAPI Frontend"
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{8,128}$"


class TravelRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, pattern=THREAD_ID_PATTERN)


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=8, max_length=128, pattern=THREAD_ID_PATTERN)
    approved: bool
    feedback: str = Field(default="", max_length=2000)
    action: str = Field(default="", max_length=32)


class ClarifyRequest(BaseModel):
    thread_id: str = Field(min_length=8, max_length=128, pattern=THREAD_ID_PATTERN)
    details: dict[str, Any] = Field(default_factory=dict)


class SelectionRequest(BaseModel):
    thread_id: str = Field(min_length=8, max_length=128, pattern=THREAD_ID_PATTERN)
    choice_id: str = Field(default="", max_length=64)
    choice_ids: list[str] = Field(default_factory=list)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.get("/api/auth/config")
async def auth_config():
    return {
        "enabled": AUTH_ENABLED,
        "supabase_url": SUPABASE_URL if AUTH_ENABLED else "",
        "supabase_anon_key": SUPABASE_ANON_KEY if AUTH_ENABLED else "",
    }


@app.post("/api/travel")
async def travel_planner(
    request: Request,
    request_data: TravelRequest,
    user_id: str | None = Depends(require_user_if_enabled),
):
    started = time.perf_counter()
    try:
        _enforce_rate_limit(request, user_id)
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty.",
                },
            )

        scoped_thread_id = _resolve_thread_id(request_data.thread_id, user_id)

        result = await asyncio.to_thread(
            run_travel_agent,
            user_input=user_message,
            thread_id=scoped_thread_id,
        )
        await asyncio.to_thread(persist_trip_snapshot, get_pool(), result, user_id=user_id)

        logger.info(
            "POST /api/travel 200 in %.2fs (thread=%s)",
            time.perf_counter() - started,
            str(result.get("thread_id", ""))[:12],
        )
        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "POST /api/travel failed in %.2fs (%s)",
            time.perf_counter() - started,
            type(exc).__name__,
        )

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "An internal error occurred while processing your travel request.",
            },
        )


@app.post("/api/travel/clarify")
async def clarify_travel_details(
    request: Request,
    request_data: ClarifyRequest,
    user_id: str | None = Depends(require_user_if_enabled),
):
    started = time.perf_counter()
    try:
        _enforce_rate_limit(request, user_id)
        scoped_thread_id = _resolve_thread_id(request_data.thread_id, user_id)
        result = await asyncio.to_thread(
            resume_travel_clarification,
            thread_id=scoped_thread_id,
            details=request_data.details,
        )
        logger.info(
            "POST /api/travel/clarify 200 in %.2fs (thread=%s)",
            time.perf_counter() - started,
            str(result.get("thread_id", ""))[:12],
        )
        return JSONResponse(content={"success": True, **result})
    except ValueError as exc:
        msg = str(exc)
        status_code = 409 if "not waiting on" in msg else 400
        raise HTTPException(status_code=status_code, detail=msg) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "POST /api/travel/clarify failed in %.2fs (%s)",
            time.perf_counter() - started,
            type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "An internal error occurred while updating trip details.",
            },
        )


@app.post("/api/travel/select")
async def select_travel_option(
    request: Request,
    request_data: SelectionRequest,
    user_id: str | None = Depends(require_user_if_enabled),
):
    started = time.perf_counter()
    try:
        _enforce_rate_limit(request, user_id)
        if not request_data.choice_id.strip() and not [c for c in request_data.choice_ids if str(c).strip()]:
            raise HTTPException(status_code=400, detail="Please select at least one option.")
        scoped_thread_id = _resolve_thread_id(request_data.thread_id, user_id)
        result = await asyncio.to_thread(
            resume_travel_selection,
            thread_id=scoped_thread_id,
            choice_id=request_data.choice_id,
            choice_ids=request_data.choice_ids,
        )
        logger.info(
            "POST /api/travel/select 200 in %.2fs (thread=%s, choice=%s)",
            time.perf_counter() - started,
            str(result.get("thread_id", ""))[:12],
            request_data.choice_id,
        )
        return JSONResponse(content={"success": True, **result})
    except ValueError as exc:
        msg = str(exc)
        status_code = 409 if "not waiting on" in msg else 400
        raise HTTPException(status_code=status_code, detail=msg) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "POST /api/travel/select failed in %.2fs (%s)",
            time.perf_counter() - started,
            type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "An internal error occurred while applying your selection.",
            },
        )


@app.post("/api/travel/approve")
async def approve_travel_plan(
    request: Request,
    request_data: ApprovalRequest,
    user_id: str | None = Depends(require_user_if_enabled),
):
    started = time.perf_counter()
    try:
        _enforce_rate_limit(request, user_id)
        req_action = (request_data.action or "").strip().lower()
        if req_action and req_action not in {
            "approve",
            "revise",
            "change_flight",
            "change_attractions",
            "change_hotel",
        }:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": f"Unsupported approval action '{req_action}'.",
                },
            )
        if not request_data.approved and req_action in {"", "revise"} and not request_data.feedback.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Please provide revision feedback when rejecting the draft.",
                },
            )

        scoped_thread_id = _resolve_thread_id(request_data.thread_id, user_id)

        result = await asyncio.to_thread(
            resume_travel_agent,
            thread_id=scoped_thread_id,
            approved=request_data.approved,
            feedback=request_data.feedback,
            action=req_action,
        )
        await asyncio.to_thread(persist_trip_snapshot, get_pool(), result, user_id=user_id)
        await asyncio.to_thread(
            persist_approval_record,
            get_pool(),
            scoped_thread_id,
            action=req_action or ("approve" if request_data.approved else "revise"),
            feedback=request_data.feedback,
            approved=request_data.approved,
        )

        logger.info(
            "POST /api/travel/approve 200 in %.2fs (thread=%s, approved=%s)",
            time.perf_counter() - started,
            str(result.get("thread_id", ""))[:12],
            request_data.approved,
        )
        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except ValueError as exc:
        msg = str(exc)
        status_code = 409 if "not waiting on" in msg else 400
        raise HTTPException(status_code=status_code, detail=msg) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "POST /api/travel/approve failed in %.2fs (%s)",
            time.perf_counter() - started,
            type(exc).__name__,
        )

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "An internal error occurred while resuming the travel workflow.",
            },
        )


@app.get("/api/travel/status/{thread_id}")
async def travel_status(
    thread_id: str,
    request: Request,
    user_id: str | None = Depends(require_user_if_enabled),
):
    try:
        _enforce_rate_limit(request, user_id)
        scoped_thread_id = _resolve_thread_id(thread_id, user_id)
        result = await asyncio.to_thread(get_travel_status, scoped_thread_id)
        return JSONResponse(content={"success": True, **result})
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("GET /api/travel/status failed (%s)", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": "Could not retrieve workflow status."},
        )


@app.get("/health")
async def health_check():
    db_ok, db_status = is_database_ready()
    return {
        "status": "ok" if db_ok else "degraded",
        "database": db_status,
        "message": "TripMate AI API is running",
        "features": [
            "supervisor_agent",
            "input_guardrail",
            "human_in_the_loop",
        ],
    }


@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
