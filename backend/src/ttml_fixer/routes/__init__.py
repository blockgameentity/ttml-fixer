"""API routes for the TTML Fixer.

Upload and search submissions go through **one durable submission service**
(:mod:`ttml_fixer.services.submission`, roadmap R3): each request gets one
public job ID backed by the durable job store, acknowledged only after safe
spooling and durable queue admission.  Status and download reads are
owner-checked durable state, so polling survives an API restart.

Public contract compatibility:

* Status values stay the seven legacy strings (``pending``, ``downloading``,
  ``transcribing``, ``aligning``, ``formatting``, ``completed``, ``failed``).
* Response bodies keep every legacy field; new fields are additive only
  (``terminal_reason`` and advisory ``queue`` metadata; ``eta_s`` is always
  ``null`` until real service history exists).
* Legacy error ``detail`` strings are preserved; structured admission
  rejections add ``code``/``retry_after_s`` and a ``Retry-After`` header
  (429 per-principal quota, 503 global capacity, 413 oversized payloads).
* ``GET /api/status/{id}`` supports optional ``?summary=1`` and
  ``If-None-Match``/ETag 304 for unchanged polls; the legacy full body stays
  the default.
"""

import asyncio
import json
from typing import Any

from fastapi import APIRouter, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field, ValidationError

from .. import config
from ..models import ProcessingStatus, TrackContext
from ..services import submission
from ..services.feedback import record_feedback

router = APIRouter(prefix="/api", tags=["ttml"])


# Submission seams: the routes call these module-level names so tests can
# substitute fakes and the durable service owns identity/queueing.  The
# legacy calling conventions are preserved (see test_api_contract.py).
process_from_search = submission.submit_search
process_audio = submission.submit_upload


async def _rate_limit_response(principal: str | None, surface: str) -> JSONResponse | None:
    try:
        from .. import metrics

        surface_counter = {
            "poll": "poll_requests_total",
            "download": "download_requests_total",
            "feedback": "feedback_requests_total",
            "cancel": "cancel_requests_total",
            "result_lookup": "result_lookup_requests_total",
        }.get(surface)
        if surface_counter:
            metrics.increment(surface_counter)
        safe_principal = principal if isinstance(principal, str) else None
        await submission.get_service().check_surface_rate(safe_principal, surface)
    except Exception as exc:
        rejection = _rejection_response(exc)
        if rejection is not None:
            return rejection
        raise
    return None


@router.post("/feedback")
async def submit_feedback(
    payload: dict[str, Any],
    principal: str | None = Header(None, alias=submission.PRINCIPAL_HEADER),
):
    """Accept a correction only when the client explicitly opted in.

    The endpoint intentionally accepts presentation metadata rather than audio
    or model inputs. This keeps the active-learning loop useful without making
    feedback collection implicit or changing alignment behavior.
    """
    limited = await _rate_limit_response(principal, "feedback")
    if limited is not None:
        return limited
    if payload.get("opted_in") is not True:
        raise HTTPException(400, "Feedback requires explicit opt-in")
    try:
        return record_feedback(payload)
    except Exception as exc:
        from ..services.feedback import FeedbackCapacityError, FeedbackPayloadError

        if isinstance(exc, FeedbackPayloadError):
            raise HTTPException(413, "Feedback exceeds the allowed payload limits.") from exc
        if isinstance(exc, FeedbackCapacityError):
            raise HTTPException(503, "Feedback retention capacity is full.") from exc
        raise


def _parse_upload_sentences(payload: str | None) -> list[dict] | None:
    """Parse the legacy JSON form field without leaking 500s for bad input."""
    if not payload:
        return None
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "Invalid sentences JSON") from exc
    if not isinstance(parsed, list):
        raise HTTPException(400, "sentences must be a JSON array")
    for sentence in parsed:
        if not isinstance(sentence, dict):
            raise HTTPException(400, "Each sentence must be an object")
        if not all(key in sentence for key in ("text", "start_ms", "end_ms")):
            raise HTTPException(400, "Each sentence must have text, start_ms, end_ms")
    return parsed


def _parse_track_context(payload: str | None) -> TrackContext | None:
    """Parse optional multipart context and map client errors to HTTP 400."""
    if not payload:
        return None
    try:
        return TrackContext.model_validate_json(payload)
    except (ValidationError, ValueError) as exc:
        # ``model_validate_json`` raises pydantic-core ValidationError for both
        # malformed JSON and schema mismatches. Do not turn client input into a
        # generic server error, and do not expose a traceback in the response.
        raise HTTPException(400, "Invalid track_context JSON") from exc


@router.get("/models/status")
async def models_status():
    """Report model downloads in legacy mode or persisted worker state in worker mode.

    The legacy ``models`` list is unchanged for in-process deployments. A
    worker-mode API cannot inspect model objects or import their registry; it
    returns an empty list plus the lightweight worker state persisted by the
    separate worker service.
    """
    if config.settings().execution_mode == "worker":
        return {
            "models": [],
            "execution_mode": "worker",
            "worker": config.read_worker_state(),
        }
    from ..services import model_registry

    return {"models": model_registry.status()}


class SyncFromSearchRequest(BaseModel):
    """Request body for metadata-driven YouTube Music lyric sync.

    New clients send the current title, artist, album, duration, and Spotify URI.
    ``query`` and ``track_context`` remain accepted for older plugin builds.
    """

    query: str | None = None
    title: str | None = None
    artist: str | None = None
    artists: list[str] = Field(default_factory=list)
    album: str | None = None
    spotify_uri: str | None = None
    duration_ms: int | None = None
    version_tags: list[str] = Field(default_factory=list, alias="versionTags")
    lyrics: str | None = None
    sentences: list[dict] | None = None
    track_context: TrackContext | None = None


class SubmissionAckBody(BaseModel):
    """Acknowledgement body: legacy ``id``/``message`` plus additive ``queue``."""

    model_config = {"extra": "allow"}

    id: str
    message: str
    queue: dict | None = None


def _ack(result: Any, message: str) -> SubmissionAckBody:
    """Build the legacy acknowledgement body plus additive queue metadata."""
    return SubmissionAckBody(
        id=result.id,
        message=message,
        queue=getattr(result, "queue", None),
    )


def _rejection_response(exc: BaseException) -> JSONResponse | None:
    """Map a structured admission/validation rejection to its HTTP response.

    Recognises any exception carrying ``http_status`` / ``code`` /
    ``public_message`` (and optional ``retry_after_s``) — the shape shared by
    ``services.admission`` and ``services.validation`` errors.  The body keeps
    the legacy ``detail`` key and adds ``code`` / ``retry_after_s``; 429/503
    responses carry ``Retry-After``.  Returns ``None`` for other exceptions.
    """
    status = getattr(exc, "http_status", None)
    if not isinstance(status, int):
        return None
    message = str(getattr(exc, "public_message", None) or "The request was rejected.")
    code = str(getattr(exc, "code", None) or "request_rejected")
    retry_after = getattr(exc, "retry_after_s", None)
    from .. import metrics

    metrics.increment("request_rejections_total")
    body = {
        "detail": message,
        "code": code,
        "retry_after_s": float(retry_after) if retry_after is not None else None,
    }
    headers: dict[str, str] = {}
    if retry_after is not None:
        headers["Retry-After"] = str(max(1, int(float(retry_after))))
    return JSONResponse(status_code=status, content=body, headers=headers)


@router.post("/upload")
async def upload_audio(
    file: UploadFile = File(...),
    lyrics: str | None = Form(None),
    sentences: str | None = Form(None),
    track_context: str | None = Form(None),
    principal: str | None = Header(None, alias=submission.PRINCIPAL_HEADER),
):
    """Upload an audio file for TTML processing.

    Supports three modes:
    - Audio only: full transcription → alignment → TTML
    - Audio + lyrics (plain text): skip transcription, align words to audio
    - Audio + sentences (JSON): refine sentence-level timings to word-level

    Sentences format (JSON string):
    [{"text": "hello world", "start_ms": 0, "end_ms": 2000}, ...]

    The response acknowledges safe spooling and durable queue admission
    (``200`` with the legacy ``id``/``message`` fields plus additive ``queue``
    metadata); processing continues detached from this request.  Poll
    ``/api/status/{id}`` for progress and ``/api/download/{id}`` for output.
    """
    if not file.filename:
        raise HTTPException(400, "No file provided")

    allowed_types = {
        "audio/mpeg",
        "audio/mp3",
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/ogg",
        "audio/flac",
        "audio/m4a",
        "audio/x-m4a",
        "audio/aac",
    }
    if file.content_type and file.content_type not in allowed_types:
        ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
        audio_exts = {"mp3", "wav", "ogg", "flac", "m4a", "aac", "opus", "wma"}
        if ext not in audio_exts:
            raise HTTPException(400, f"Unsupported audio format: {ext}")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(400, "Empty file")

    # Parse sentence-level timings if provided
    parsed_sentences = _parse_upload_sentences(sentences)
    context = _parse_track_context(track_context)
    try:
        result = await process_audio(
            file_bytes,
            lyrics,
            parsed_sentences,
            context=context,
            principal=principal,
            filename=file.filename,
            content_type=file.content_type,
        )
    except Exception as exc:
        rejection = _rejection_response(exc)
        if rejection is not None:
            return rejection
        raise
    return _ack(result, "Processing started")


@router.get("/status/{job_id}")
async def get_status(
    job_id: str,
    summary: str | None = Query(None),
    if_none_match: str | None = Header(None, alias="If-None-Match"),
    principal: str | None = Header(None, alias=submission.PRINCIPAL_HEADER),
):
    """Get the status and result of a processing job.

    Reads durable state with ownership checks: one request can never expose
    another user's request.  The default body is the legacy full response;
    ``?summary=1`` returns a compact poll payload.  Unchanged polls may send
    ``If-None-Match`` and receive ``304`` with the current ``ETag``.
    """
    limited = await _rate_limit_response(principal, "poll")
    if limited is not None:
        return limited
    view = await submission.get_service().get_view(job_id, principal)
    if view is None:
        raise HTTPException(404, f"Job {job_id} not found")
    if if_none_match and if_none_match.strip() == view.etag:
        # RFC 9110: a 304 carries no body and no representation metadata, so
        # this must not be a JSONResponse (which would send the literal `null`).
        return Response(status_code=304, headers={"ETag": view.etag})
    wants_summary = (summary or "").strip().lower() in {"1", "true", "yes"}
    body = view.summary if wants_summary else view.body
    return JSONResponse(content=body, headers={"ETag": view.etag})


@router.get("/download/{job_id}")
async def download_ttml(
    job_id: str,
    principal: str | None = Header(None, alias=submission.PRINCIPAL_HEADER),
):
    """Download the TTML file for a completed job (owner-checked, durable)."""
    limited = await _rate_limit_response(principal, "download")
    if limited is not None:
        return limited
    view = await submission.get_service().get_view(job_id, principal)
    if view is None:
        raise HTTPException(404, f"Job {job_id} not found")
    if view.job.status != "completed":
        raise HTTPException(400, f"Job not completed (status: {view.job.status})")
    ttml_content = (view.result or {}).get("ttml_content")
    if not ttml_content:
        raise HTTPException(400, "No TTML content available")

    return PlainTextResponse(
        content=ttml_content,
        media_type="application/ttml+xml",
        headers={"Content-Disposition": f"attachment; filename=lyrics_{job_id}.ttml"},
    )


@router.post("/sync-from-search")
async def sync_from_search(
    req: SyncFromSearchRequest,
    principal: str | None = Header(None, alias=submission.PRINCIPAL_HEADER),
):
    """Search YouTube Music using track metadata, then run the pipeline.

    The plugin calls this with:
      * ``title`` / ``artist`` / ``album`` - current Spotify track metadata
      * ``duration_ms``  - expected duration, used to reject wrong versions
      * ``spotify_uri``  - stable track identity for diagnostics and cache keys
      * ``lyrics``       - optional unsynced lyrics text (skips transcription)
      * ``sentences``    - optional line-level timings to refine to word-level

    The backend downloads matching audio from YouTube Music, verifies the
    duration is within tolerance, and runs the same durable submission path
    as ``/api/upload``: one public job ID, acknowledged after durable queue
    admission. The client polls ``/api/status/{id}`` until completion.
    """
    context = req.track_context
    title = req.title or (context.title if context else None)
    artists = list(req.artists or (context.artists if context else []))
    artist = req.artist or (artists[0] if artists else None)
    album = req.album or (context.album if context else None)
    duration_ms = req.duration_ms or (context.duration_ms if context else None)
    spotify_uri = req.spotify_uri or (context.spotify_uri if context else None)
    if not title and not req.query:
        raise HTTPException(400, "title or query is required")
    try:
        result = await process_from_search(
            query=req.query,
            duration_ms=duration_ms,
            lyrics=req.lyrics,
            sentences=req.sentences,
            title=title,
            artist=artist,
            artists=artists,
            album=album,
            spotify_uri=spotify_uri,
            context=context,
            version_tags=req.version_tags,
            principal=principal,
        )
    except Exception as exc:
        rejection = _rejection_response(exc)
        if rejection is not None:
            return rejection
        raise
    return _ack(result, "Downloading and processing")


@router.post("/cancel/{job_id}")
async def cancel_job(
    job_id: str,
    principal: str | None = Header(None, alias=submission.PRINCIPAL_HEADER),
):
    """Cancel/detach this owner's subscription without disrupting other jobs."""
    limited = await _rate_limit_response(principal, "cancel")
    if limited is not None:
        return limited
    service = submission.get_service()
    view = await service.get_view(job_id, principal)
    if view is None:
        raise HTTPException(404, f"Job {job_id} not found")
    owner = submission.normalize_principal(principal)
    cancelled = await asyncio.to_thread(service.store.cancel_job, job_id, owner)
    return {
        "id": job_id,
        "cancelled": cancelled,
        "status": "failed" if cancelled else view.job.status,
        "terminal_reason": "cancelled_by_owner" if cancelled else view.job.terminal_reason,
    }


@router.get("/result-by-recording/{recording_id}")
async def result_by_recording(
    recording_id: str,
    principal: str | None = Header(None, alias=submission.PRINCIPAL_HEADER),
):
    """Latest pipeline result for a client-supplied recording id.

    Recording ids are stable per-recording identifiers supplied in
    ``track_context.providerRecordingId`` (limusic passes the YouTube video id
    of the playing upload). A completed result is served from the durable
    result cache through the recording index; an in-flight job is reported so
    the client can poll ``/api/status/{job_id}``. 404 means this recording has
    never been processed.
    """
    limited = await _rate_limit_response(principal, "result_lookup")
    if limited is not None:
        return limited
    owner = submission.normalize_principal(principal)
    from ..services.cache_identity import scope_for_owner

    scope = scope_for_owner(owner, private_input=True)
    if scope is None:
        raise HTTPException(404, "no result for this recording")

    if config.settings().execution_mode == "worker":
        # Search only this authenticated owner's persisted request metadata.
        # This remains model-stack-free and cannot expose another tenant's ID.
        service = submission.get_service()
        jobs = await asyncio.to_thread(service.store.list_jobs_any, owner=owner, limit=1000)
        running = next(
            (
                job
                for job in jobs
                if (job.presentation or {}).get("recording_id") == recording_id
                and not job.is_terminal
            ),
            None,
        )
        if running is not None:
            return {"state": "running", "job_id": running.id, "status": running.status}
        from ..services import result_cache

        cached = result_cache.lookup_recording(recording_id, scope=scope)
    else:
        from ..services import pipeline

        running = pipeline.find_job_by_recording(recording_id, scope=scope)
        if running is not None and running.status not in (
            ProcessingStatus.COMPLETED,
            ProcessingStatus.FAILED,
        ):
            return {"state": "running", "job_id": running.id, "status": running.status}
        cached = pipeline.get_cached_result_by_recording(recording_id, scope=scope)
    if cached is not None:
        return {"state": "completed", "result": cached}
    raise HTTPException(404, "no result for this recording")
