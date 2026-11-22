"""TTML Fixer - FastAPI application."""

import asyncio
import importlib
import ipaddress
import json
import logging
import os
import threading
import urllib.parse
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Resolve configuration before importing service modules. Worker mode keeps
# this API import graph lightweight and model-stack-free.
from . import config  # noqa: E402

config.apply_startup_environment()
from .config import settings as resolve_settings  # noqa: E402
from .routes import router  # noqa: E402
from .services import submission  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _public_instance_enabled() -> bool:
    return os.environ.get("TTML_FIXER_PUBLIC_INSTANCE", "").strip().casefold() in {
        "1",
        "true",
        "yes",
        "on",
    }


_TOKEN_STORE_LOCK = threading.Lock()
#: One cached token store: public mode always reads a single database, and the
#: store opens a fresh SQLite connection per operation, so caching the object is
#: both safe and bounded.
_TOKEN_STORE_CACHE: tuple[str, Any] | None = None


def _token_store(db_path: str) -> Any:
    """Return the process-local token store for ``db_path``.

    ``ApiTokenStore`` prepares the file, runs its DDL and then opens a fresh
    connection per operation.  Rebuilding it on every authenticated request
    therefore repeated that work (and took a journal-mode lock) once per
    request.  Caching one instance keeps revocation visible — every call still
    opens a new connection and re-reads the table.
    """
    global _TOKEN_STORE_CACHE

    with _TOKEN_STORE_LOCK:
        cached = _TOKEN_STORE_CACHE
        if cached is not None and cached[0] == db_path:
            return cached[1]
        from .services.api_tokens import TokenStore

        store = TokenStore(db_path)
        _TOKEN_STORE_CACHE = (db_path, store)
        return store


def _optional_module(name: str) -> Any:
    """Import an optional server-internal module, or ``None`` when absent."""
    try:
        return importlib.import_module(name)
    except Exception:  # pragma: no cover - depends on the server implementation
        logger.debug("optional server module %s is unavailable", name)
        return None


def _client_disconnect_types() -> tuple[type[BaseException], ...]:
    """Exception types meaning the peer went away, so nobody can be answered."""
    types: list[type[BaseException]] = [ConnectionError]
    for module_name, attribute in (
        ("starlette.requests", "ClientDisconnect"),
        ("uvicorn.protocols.utils", "ClientDisconnected"),
    ):
        module = _optional_module(module_name)
        if module is None:
            continue
        candidate = getattr(module, attribute, None)
        if isinstance(candidate, type) and issubclass(candidate, BaseException):
            types.append(candidate)
    return tuple(types)


#: Resolved once: the ASGI server implementation does not change at runtime.
_CLIENT_DISCONNECT_TYPES = _client_disconnect_types()


def _is_client_disconnect(exc: BaseException) -> bool:
    return isinstance(exc, _CLIENT_DISCONNECT_TYPES)


def public_instance_configuration(*, check_tokens: bool = False) -> dict[str, Any]:
    """Validate security-critical public-mode settings without loading models."""
    if not _public_instance_enabled():
        return {"enabled": False}
    token_db = os.environ.get("TTML_FIXER_API_TOKEN_DB", "").strip()
    origins = _cors_origins()
    if not token_db:
        raise RuntimeError("public mode requires TTML_FIXER_API_TOKEN_DB")
    if not origins or any(origin == "*" or origin.casefold() == "null" for origin in origins):
        raise RuntimeError("public mode requires explicit non-wildcard CORS origins")
    for origin in origins:
        try:
            parsed_origin = urllib.parse.urlsplit(origin)
            valid_port = parsed_origin.port is None or 1 <= parsed_origin.port <= 65535
        except ValueError:
            valid_port = False
            parsed_origin = None
        if (
            parsed_origin is None
            or parsed_origin.scheme.casefold() not in {"https", "chrome-extension", "moz-extension"}
            or not parsed_origin.hostname
            or parsed_origin.username is not None
            or parsed_origin.password is not None
            or parsed_origin.path not in {"", "/"}
            or parsed_origin.query
            or parsed_origin.fragment
            or not valid_port
        ):
            raise RuntimeError(
                "public mode CORS origins must be explicit HTTPS or extension origins"
            )
    proxy_values = [
        value.strip()
        for value in os.environ.get("TTML_FIXER_TRUSTED_PROXY_CIDRS", "").split(",")
        if value.strip()
    ]
    try:
        trusted_proxies = [str(ipaddress.ip_network(value, strict=False)) for value in proxy_values]
    except ValueError as exc:
        raise RuntimeError("TTML_FIXER_TRUSTED_PROXY_CIDRS is invalid") from exc
    if check_tokens and _token_store(token_db).active_count() < 1:
        raise RuntimeError("public mode requires at least one active API token")
    return {
        "enabled": True,
        "token_db": token_db,
        "cors_origins": origins,
        "trusted_proxy_cidrs": trusted_proxies,
    }


def _trusted_forwarded_client(
    scope: dict,
    headers: dict[str, str],
    trusted_proxy_cidrs: list[str],
) -> Any:
    """Honor X-Forwarded-For only when the direct peer is trusted."""
    peer = scope.get("client")
    if not peer or not trusted_proxy_cidrs:
        return peer
    try:
        peer_ip = ipaddress.ip_address(str(peer[0]))
        networks = [ipaddress.ip_network(value, strict=False) for value in trusted_proxy_cidrs]
    except (ValueError, TypeError, IndexError):
        return peer
    if not any(peer_ip in network for network in networks):
        return peer
    forwarded = headers.get("x-forwarded-for", "")
    if not forwarded:
        return peer
    try:
        chain = [ipaddress.ip_address(item.strip()) for item in forwarded.split(",")]
    except ValueError:
        return peer
    for hop in reversed(chain):
        if any(hop in network for network in networks):
            continue
        return (str(hop), peer[1])
    return peer


class PublicAuthMiddleware:
    """Bearer-token authentication for explicit public-instance mode."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or not _public_instance_enabled():
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path") or "")
        method = str(scope.get("method") or "").upper()
        if path == "/health" or method == "OPTIONS":
            await self.app(scope, receive, send)
            return
        try:
            settings = public_instance_configuration()
            headers = {
                key.decode("latin-1").lower(): value.decode("latin-1")
                for key, value in scope.get("headers", [])
            }
            authorization = headers.get("authorization", "")
            scheme, separator, token = authorization.partition(" ")
            if scheme.casefold() != "bearer" or not separator or not token.strip():
                from .metrics import increment

                increment("auth_failures_total")
                await self._reject(send, 401, "authentication_required")
                return
            principal = _token_store(settings["token_db"]).authenticate(token.strip())
        except RuntimeError:
            await self._reject(send, 503, "public_instance_misconfigured")
            return
        except Exception:
            logger.exception("public API token verification failed")
            await self._reject(send, 503, "authentication_unavailable")
            return
        if not principal:
            from .metrics import increment

            increment("auth_failures_total")
            await self._reject(send, 401, "invalid_api_token")
            return
        principal_header = submission.PRINCIPAL_HEADER.encode("ascii")
        auth_headers = [
            (key, value)
            for key, value in scope.get("headers", [])
            if key.lower() != principal_header
        ]
        auth_headers.append((principal_header, principal.encode("utf-8")))
        authenticated_scope = dict(scope)
        authenticated_scope["headers"] = auth_headers
        authenticated_scope["client"] = _trusted_forwarded_client(
            scope, headers, settings["trusted_proxy_cidrs"]
        )
        await self.app(authenticated_scope, receive, send)

    @staticmethod
    async def _reject(send: Any, status: int, code: str) -> None:
        body = json.dumps({"detail": "Authentication is required.", "code": code}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class _BodyTooLarge(Exception):
    """Internal: the streamed request body exceeded the configured cap."""


class BodyLimitMiddleware:
    """Bounded request-body streaming at the ASGI boundary.

    Handler-level validation of an already-parsed ``UploadFile`` cannot
    prevent multipart spool abuse: the multipart parser has already buffered
    the body to disk by then.  This pure-ASGI middleware therefore counts raw
    body chunks as they arrive and aborts with the structured ``413`` shape
    (``{"detail", "code", "retry_after_s"}``) as soon as the cap is exceeded,
    before any route runs.  A declared ``Content-Length`` above the cap is
    rejected without reading a single body byte; chunked bodies without a
    length are capped while streaming.  The cap is the configured upload
    limit plus a fixed multipart/form overhead allowance.

    A client disconnect aborts only the request: durable work admitted
    earlier keeps running for its subscribers (roadmap R8.7), and the
    submission layer releases its upload reservation and partial spool.
    """

    #: Multipart/form overhead (other form fields, boundaries) on top of the
    #: configured upload byte cap.
    MULTIPART_OVERHEAD_BYTES = 1024 * 1024
    FEEDBACK_BODY_MAX_BYTES = 64 * 1024

    def __init__(self, app: Any, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = int(max_body_bytes)

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        max_body_bytes = self.max_body_bytes
        if scope.get("path") == "/api/feedback":
            max_body_bytes = min(
                max_body_bytes or self.FEEDBACK_BODY_MAX_BYTES,
                self.FEEDBACK_BODY_MAX_BYTES,
            )
        if max_body_bytes <= 0:
            await self.app(scope, receive, send)
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        content_length = headers.get("content-length")
        if content_length is not None:
            try:
                declared = int(content_length)
            except ValueError:
                declared = -1
            if declared > max_body_bytes:
                await self._reject(send)
                return
        received = 0
        overflow = False

        async def limited_receive() -> dict:
            nonlocal received, overflow
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > max_body_bytes:
                    overflow = True
                    raise _BodyTooLarge()
            return message

        started = False
        replaced = False

        async def tracking_send(message: dict) -> None:
            nonlocal started, replaced
            if overflow and not replaced:
                # Some routers (e.g. FastAPI's form parser catch-all) swallow
                # the overflow exception and answer with their own error
                # response.  Replace whatever they produce with the documented
                # 413 shape exactly once and drop their response wholesale.
                if message.get("type") == "http.response.start":
                    replaced = True
                    await self._reject(send)
                return
            if replaced:
                return
            if message.get("type") == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if started or replaced:
                raise
            await self._reject(send)
        except Exception as exc:
            if started:
                raise
            if _is_client_disconnect(exc):
                # Client disconnects surface as transport exceptions from
                # ``receive``; there is no client left to answer.  Durable work
                # admitted before the disconnect is intentionally unaffected.
                logger.debug("request aborted before a response was sent: %s", exc)
                return
            # Anything else is a real server error.  Let it propagate so
            # Starlette's ServerErrorMiddleware logs the traceback and answers
            # 500: swallowing it here loses the traceback entirely and leaves
            # the peer with an empty reply.
            raise

    async def _reject(self, send: Any) -> None:
        body = json.dumps(
            {
                "detail": "The request body exceeds the maximum allowed size.",
                "code": "payload_too_large",
                "retry_after_s": None,
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("latin-1")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


async def _preload_models() -> None:
    """Warm in-process request models in a deterministic, GPU-safe order."""
    from .services import lease
    from .services.aligner import get_aligner
    from .services.ctc_aligner import enabled as ctc_enabled
    from .services.ctc_aligner import get_ctc_aligner
    from .services.separator import get_separator
    from .services.transcriber import get_transcriber

    warmers = [
        ("aligner", lambda: get_aligner().load()),
        ("transcriber", lambda: get_transcriber().load()),
        ("demucs", lambda: get_separator().load()),
    ]
    if ctc_enabled():
        warmers.append(("ctc", lambda: get_ctc_aligner().load()))
    for name, warmer in warmers:
        try:
            async with lease.gpu_lease(f"preload-{name}"):
                await asyncio.to_thread(warmer)
            logger.info("Startup preload complete: %s", name)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Startup preload failed for %s; preserving lazy loading fallback.",
                name,
            )


async def _startup_warmup() -> None:
    """Warm request-path speech models without starting a formatter process."""
    from .constants import preload_models

    if preload_models():
        await _preload_models()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events, isolated by the validated execution mode."""
    logger.info("TTML Fixer backend starting...")
    startup_task = None
    service = None
    gpu_guard = None
    public_config = public_instance_configuration(check_tokens=True)
    app.state.public_instance = bool(public_config.get("enabled"))
    if public_config.get("enabled") and public_config["cors_origins"] != _APP_CORS_ORIGINS:
        raise RuntimeError("public CORS configuration changed after application startup")
    worker_mode = resolve_settings().execution_mode == "worker"
    try:
        if worker_mode:
            # No model registry, Torch, download, warmup, or in-process
            # dispatcher on the enqueue-only API. SQLite reconciliation is
            # lightweight and preserves durable polling after API restarts.
            service = submission.get_service()
            await service.startup()
            app.state.submission = service
            app.state.startup_task = None
            logger.info("API execution mode: worker (enqueue-only).")
            yield
            return

        # Preserve legacy in-process behavior, but defer the model stack import
        # until this mode actually starts its lifecycle.
        from .constants import preload_models
        from .services import gpu_guard, kernels, model_registry

        kernels.apply()
        gpu_guard.apply()
        await model_registry.ensure_all()
        if preload_models():
            logger.info("Startup model preload enabled.")
            startup_task = asyncio.create_task(_startup_warmup(), name="ttml-startup-warmup")
            try:
                await startup_task
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Startup warmup task exited unexpectedly.")
        else:
            logger.info("Startup model preload disabled.")
        app.state.startup_task = startup_task
        service = submission.get_service()
        await service.startup()
        app.state.submission = service
        yield
    finally:
        if startup_task is not None and not startup_task.done():
            startup_task.cancel()
        if startup_task is not None:
            try:
                await startup_task
            except asyncio.CancelledError:
                logger.info("Startup warmup cancelled.")
            except Exception:
                logger.exception("Startup warmup task exited unexpectedly.")
        if gpu_guard is not None:
            # Hand VRAM back promptly rather than waiting on interpreter teardown.
            gpu_guard.release()
        service = service or getattr(app.state, "submission", None)
        if service is not None:
            service.close()
        logger.info("TTML Fixer backend shutting down.")


def _cors_origins() -> list[str]:
    """Return configured origins; wildcard is local-only and credentials stay off."""
    default = "" if _public_instance_enabled() else "*"
    raw = os.environ.get("TTML_FIXER_CORS_ORIGINS", default)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


_APP_CORS_ORIGINS = _cors_origins()

app = FastAPI(
    title="TTML Fixer",
    description="Word-level lyric synchronization for songs using ML",
    version="0.1.0",
    lifespan=lifespan,
)

# Bounded streaming body limit (roadmap R3.2): caps multipart spool abuse at
# the ASGI boundary before any handler parses an UploadFile.  Outermost after
# CORS so preflights never hit the cap.
app.add_middleware(
    BodyLimitMiddleware,
    max_body_bytes=(
        resolve_settings().max_upload_bytes + BodyLimitMiddleware.MULTIPART_OVERHEAD_BYTES
    ),
)

app.add_middleware(PublicAuthMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_APP_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "If-None-Match",
        submission.PRINCIPAL_HEADER,
    ],
)

app.include_router(router)


@app.get("/metrics")
async def operational_metrics():
    """Return bounded aggregate operations data without user/media labels."""
    from . import metrics

    settings = resolve_settings()
    worker_state = config.read_worker_state()
    try:
        service = submission.get_service()
        store_counts = service.store.counts()
        queue = service.store.queue_metrics()
        spool = service.artifacts.stats()
        storage = {
            "spool_bytes": spool.bytes,
            "spool_files": spool.count,
            "spool_reserved_bytes": spool.reserved_bytes,
            "spool_reservations": spool.reservations,
            "spool_limit_bytes": settings.spool_max_bytes,
        }
    except Exception:
        store_counts = {}
        queue = {"depth": 0, "oldest_age_s": 0.0}
        storage = {"available": False}
    return {
        "process": {
            "execution_mode": settings.execution_mode,
            "profile": settings.profile,
            "cpu_budget": settings.cpu_budget,
            "model_device": settings.model_device,
            "torch_intraop_threads": settings.torch_intraop_threads,
            "torch_interop_threads": settings.torch_interop_threads,
            "max_concurrent_jobs": settings.max_concurrent_jobs,
        },
        "queue": queue,
        "store_counts": store_counts,
        "storage": storage,
        "worker": {
            "state": worker_state.get("state", "offline"),
            "age_s": worker_state.get("age_s"),
            "memory_rss_bytes": worker_state.get("memory_rss_bytes"),
            "memory_safe": worker_state.get("memory_safe"),
            "disk_free_bytes": worker_state.get("disk_free_bytes"),
            "disk_safe": worker_state.get("disk_safe"),
            "child_restart_count": worker_state.get("child_restart_count", 0),
            "stage_durations": worker_state.get("stage_durations", {}),
        },
        "process_local": metrics.snapshot(),
    }


@app.get("/ready")
async def readiness():
    """Report processing readiness separately from API liveness."""
    if resolve_settings().execution_mode != "worker":
        return {"status": "ready", "execution_mode": "in_process"}
    worker_state = config.read_worker_state()
    ready = (
        worker_state.get("state") in {"ready", "busy"}
        and worker_state.get("memory_safe") is True
        and worker_state.get("disk_safe") is True
    )
    if not ready:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "execution_mode": "worker",
                "worker_state": worker_state.get("state", "offline"),
            },
        )
    return {"status": "ready", "execution_mode": "worker"}


@app.get("/health")
async def health():
    """Lightweight liveness; worker readiness is persisted independently.

    Public mode answers with the bare status only.  This endpoint is reachable
    without a bearer token, so it must not disclose worker memory, disk, or
    stage timings to unauthenticated callers; authenticated `/metrics` and
    `/ready` remain available for that detail.
    """
    if _public_instance_enabled():
        return {"status": "ok"}
    if resolve_settings().execution_mode == "worker":
        return {
            "status": "ok",
            "execution_mode": "worker",
            "free_vram_mib": None,
            "worker": config.read_worker_state(),
        }
    from .services import gpu_guard

    return {
        "status": "ok",
        "execution_mode": "in_process",
        "free_vram_mib": gpu_guard.free_vram_mib(),
    }
