"""Processing pipeline orchestrator.

Coordinates the three-stage ML pipeline:
1. Transcription (if no lyrics provided)
2. Word-level forced alignment
3. TTML formatting

Supports three input modes:
- Audio only: full ASR + alignment + TTML
- Audio + unsynced lyrics: skip ASR, align + TTML
- Audio + sentence-synced lyrics: refine to word-level + TTML
"""

import asyncio
import contextlib
import hashlib
import inspect
import logging
import math
import threading
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch  # pyright: ignore[reportMissingImports]
from pydantic import ValidationError

from ..constants import (
    check_lyrics_enabled,
    dense_gap_max_ms,
    dense_max_words,
    download_concurrency,
    keep_models_loaded,
    lyrics_providers_enabled,
    max_concurrent_jobs,
    reconcile_cache_enabled,
    skip_dense_refine_enabled,
)
from ..models import ProcessingResult, ProcessingStatus, TrackContext, WordTiming
from . import audio as audio_mod
from . import cache_identity as cache_identity_mod
from . import gpu_guard, lease, result_cache
from .audio import AudioJobArtifacts, get_audio_duration, load_audio

if TYPE_CHECKING:
    from .lyric_check import Reconciliation
    from .separator import PreSeparatedAudio

logger = logging.getLogger(__name__)
_DEFAULT_PIPELINE_LOAD_AUDIO = load_audio
_decode_loader_compat_locks: dict[int, asyncio.Lock] = {}
_decode_loader_compat_locks_guard = threading.Lock()


class TranscriptionUnavailableError(RuntimeError):
    """Audio-only ASR failed or produced no lyrics (R6.2).

    The pipeline fails explicitly instead of aligning or rendering a
    placeholder error message as song lyrics.
    """

# In-memory job store (replace with DB in production)
_jobs: dict[str, ProcessingResult] = {}
# In-flight search jobs by client-supplied recording id (limusic passes its
# YouTube video id as ``provider_recording_id``): maps to (job id, cache key)
# so a song re-asked while its first job runs reuses that job instead of
# downloading the same audio twice.
_recording_jobs: dict[tuple[str, str], tuple[str, str]] = {}
_recording_jobs_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Per-job model ownership (T2.1)
# ---------------------------------------------------------------------------
# The pipeline holds each model as a process-wide singleton (``_transcriber``
# and ``_aligner``). Before T2.1 ``release_stage_models`` unloaded
# any singleton it was told to, regardless of which job loaded it. That is
# unsafe under concurrency: job B could unload job A's warm model mid-job. So
# ownership is tracked per job: ``_model_holders[name]`` is the set of job ids
# that currently own or reserve that model. Reservations are made before model
# loading/inference, so a stage transition cannot mistake an active job for an
# unused singleton. A job only releases models whose holder set contains it,
# and only unloads a model when the *last* holder releases it. When the
# resident-model policy is enabled, ``keep=()`` is overridden so stage
# transitions never unload a warm singleton.
_model_holders: dict[str, set[str]] = {
    "transcriber": set(),
    "aligner": set(),
    "separator": set(),
    "ctc": set(),
}
_holders_lock = threading.Lock()

#: Holder id used when a model is loaded by code with no owning job (direct
#: helper calls, tests). All such calls share one anonymous holder, so they
#: never unload a real job's warm model.
_ANON_JOB = "<anonymous>"


def _recording_identity(
    context: TrackContext | None,
    *,
    observed_duration_ms: int | None,
) -> dict:
    """Return deterministic recording evidence without sending it to a model."""
    if context is None or context.duration_ms is None or observed_duration_ms is None:
        return {"decision": "unchecked", "reasons": ["missing_duration_metadata"]}
    from .lyrics_providers.ranker import recording_identity_gate, version_tags

    decision = recording_identity_gate(
        title=context.title,
        artists=context.artists,
        expected_duration_ms=context.duration_ms,
        observed_duration_ms=observed_duration_ms,
        expected_isrc=context.isrc,
        expected_version=context.version_tags or version_tags(context.title, context.album),
    )
    return {
        "decision": "accept" if decision.accepted else "reject",
        "accepted": decision.accepted,
        "score": decision.score,
        "reasons": list(decision.reasons),
        "expected_duration_ms": decision.expected_duration_ms,
        "observed_duration_ms": decision.observed_duration_ms,
    }


def _cache_recording_identity(
    context: TrackContext | None,
    *,
    title: str | None = None,
    artists: list[str] | None = None,
    album: str | None = None,
    duration_ms: int | None = None,
    spotify_uri: str | None = None,
    version_tags_override: list[str] | None = None,
) -> dict:
    """Return only stable recording/version fields for cache partitioning.

    Presentation-only data such as playback offset and source-line formatting
    is intentionally excluded from this identity. Explicit version tags win;
    title/album tags are derived as a safe fallback for older clients.
    """
    from .lyrics_providers.ranker import version_tags

    title = title if title is not None else (context.title if context else None)
    artists = list(artists if artists is not None else (context.artists if context else []))
    album = album if album is not None else (context.album if context else None)
    duration_ms = duration_ms if duration_ms is not None else (
        context.duration_ms if context else None
    )
    spotify_uri = spotify_uri if spotify_uri is not None else (
        context.spotify_uri if context else None
    )
    explicit_tags = list(version_tags_override or ())
    if not explicit_tags and context and context.version_tags:
        explicit_tags = list(context.version_tags)
    derived_tags = sorted(explicit_tags or version_tags(title or "", album))
    identity = {
        "schema": 1,
        "spotify_uri": (spotify_uri or "").strip().casefold() or None,
        "spotify_id": context.spotify_id if context else None,
        "isrc": (context.isrc or "").strip().casefold() if context and context.isrc else None,
        "provider_recording_id": (
            str(context.provider_recording_id).strip()
            if context and context.provider_recording_id is not None
            else None
        ),
        "title": " ".join((title or "").casefold().split()) or None,
        "artists": [" ".join((artist or "").casefold().split()) for artist in artists if artist],
        "album": " ".join((album or "").casefold().split()) or None,
        "duration_ms": duration_ms,
        "version_tags": sorted({str(tag).casefold().strip() for tag in derived_tags if str(tag).strip()}),
    }
    # Query-only compatibility callers do not have enough information to
    # guarantee version separation. Their durable cache is therefore disabled.
    # Derived labels alone are not a stable recording identifier: two unrelated
    # songs can both be called "Live" or "Remix".
    identity["cacheable"] = bool(
        identity["spotify_uri"]
        or identity["isrc"]
        or identity["provider_recording_id"]
    )
    return identity


def _cache_settings(context: TrackContext | None, settings_fingerprint: dict) -> dict:
    """Keep output-affecting context in the key, excluding client offset."""
    return {
        **settings_fingerprint,
        "lyrics_level": context.lyrics_level if context else None,
        "locale": context.locale if context else None,
        "source_lines": context.source_lines if context else None,
    }


def _current_runtime_devices() -> dict[str, str] | None:
    """Report effective devices of already-instantiated models without loading them."""
    from . import aligner as aligner_mod
    from . import ctc_aligner as ctc_mod
    from . import separator as separator_mod
    from . import transcriber as transcriber_mod

    instances = {
        "asr": getattr(transcriber_mod, "_transcriber", None),
        "aligner": getattr(aligner_mod, "_aligner", None),
        "demucs": getattr(separator_mod, "_separator", None),
        "mms_fa": getattr(ctc_mod, "_ctc_aligner", None),
    }
    devices = {
        name: str(instance.device).casefold()
        for name, instance in instances.items()
        if instance is not None and getattr(instance, "device", None) is not None
    }
    return devices or None


async def _resolve_provider_lyrics(context: TrackContext | None):
    """Resolve lyrics only through explicitly enabled, terms-aware adapters."""
    if not lyrics_providers_enabled() or context is None:
        return None
    if not context.title or not context.artists:
        return None
    from .lyrics_providers import (
        LRCLIBProvider,
        collect_provider_candidates,
        resolve_provider_consensus,
    )

    candidates = await collect_provider_candidates(
        [LRCLIBProvider()],
        title=context.title,
        artists=context.artists,
        album=context.album,
        duration_ms=context.duration_ms,
        isrc=context.isrc,
    )
    if not candidates:
        return None
    consensus = resolve_provider_consensus(
        candidates,
        title=context.title,
        artists=context.artists,
        duration_ms=context.duration_ms,
        isrc=context.isrc,
        album=context.album,
        provider_recording_id=context.provider_recording_id,
    )
    if consensus.decision != "accept" or not consensus.lyrics:
        return {
            "lyrics": None,
            "consensus": consensus,
            "reason": consensus.reason,
        }
    return {
        "lyrics": consensus.lyrics,
        "consensus": consensus,
        "reason": consensus.reason,
    }


def _claim_loaded(job_id: str, names: Iterable[str]) -> None:
    """Reserve model names for a job before it can load or use them.

    The reservation must happen before inference. Retrospective ownership
    claims leave a window in which another job can unload a shared singleton
    while this job is still using it. Names may be reserved before the singleton
    exists; cleanup removes those reservations if the model was never loaded.
    """
    with _holders_lock:
        for name in names:
            _model_holders.setdefault(name, set()).add(job_id)


def _loaded_model_names() -> list[str]:
    """Return auxiliary and speech singleton names that are currently loaded."""
    from . import aligner as aligner_mod
    from . import ctc_aligner as ctc_mod
    from . import separator as separator_mod
    from . import transcriber as transcriber_mod

    singletons = {
        "transcriber": getattr(transcriber_mod, "_transcriber", None),
        "aligner": getattr(aligner_mod, "_aligner", None),
        "separator": getattr(separator_mod, "_separator", None),
        "ctc": getattr(ctc_mod, "_ctc_aligner", None),
    }
    return [
        name for name, instance in singletons.items()
        if instance is not None and getattr(instance, "_loaded", False)
    ]


# ---------------------------------------------------------------------------
# Job concurrency semaphore (T2.1)
# ---------------------------------------------------------------------------
# A process-wide asyncio semaphore bounds how many jobs run their GPU stages
# at once (TTML_FIXER_MAX_CONCURRENT_JOBS, default 2). Extra jobs queue here;
# the GPU stage lease then further serialises actual inference so queued jobs
# overlap their CPU/IO stages with the running job's GPU work. Like the lease,
# this is created lazily per event loop so tests that spin up many loops (and
# the FastAPI loop) each get their own instance.
_loop_job_sems: dict[int, asyncio.Semaphore] = {}
_loop_job_sems_guard = threading.Lock()


def _job_semaphore() -> asyncio.Semaphore:
    """Return the process-wide job semaphore for the running loop."""
    loop = asyncio.get_event_loop()
    key = id(loop)
    with _loop_job_sems_guard:
        sem = _loop_job_sems.get(key)
        if sem is None:
            sem = asyncio.Semaphore(max_concurrent_jobs())
            _loop_job_sems[key] = sem
    return sem


# ---------------------------------------------------------------------------
# Download slot semaphore (T2.4)
# ---------------------------------------------------------------------------
# ``process_from_search`` downloads audio *before* the job semaphore is taken:
# the download must be able to overlap another job's GPU stages, so it is not
# gated by ``max_concurrent_jobs``. But letting every queued job download at
# once would spawn unbounded yt-dlp processes, so a separate process-wide
# semaphore (TTML_FIXER_DOWNLOAD_CONCURRENCY, default 2) bounds concurrent
# downloads at the pipeline level, in lock-step with the downloader's thread
# pool. Like the job semaphore, this is created lazily per event loop so tests
# and the FastAPI loop each get their own instance.
_loop_download_sems: dict[int, asyncio.Semaphore] = {}
_loop_download_sems_guard = threading.Lock()


def _download_semaphore() -> asyncio.Semaphore:
    """Return the process-wide download-slot semaphore for the running loop."""
    loop = asyncio.get_event_loop()
    key = id(loop)
    with _loop_download_sems_guard:
        sem = _loop_download_sems.get(key)
        if sem is None:
            sem = asyncio.Semaphore(download_concurrency())
            _loop_download_sems[key] = sem
    return sem

# ---------------------------------------------------------------------------
# Lyric-reconcile result cache (T3.4)
# ---------------------------------------------------------------------------
# The reconcile pass runs a full ASR transcription just to learn which lyric
# words the audio actually sings. Re-syncing the same track with the same
# lyrics (the Spicetify plugin's most common operation) would repeat that
# expensive pass pointlessly, so memoise the result per (lyrics, audio,
# recording/version identity). A hit returns exactly the reconciliation a fresh
# ASR pass would produce, so it never changes timings, only skips redundant
# work for the same recording.
_MISSING = object()
_reconcile_cache: dict[tuple[str, str, str], object] = {}
_reconcile_cache_lock = threading.RLock()
_RECONCILE_CACHE_MAX = 256


def _reconcile_key(
    lyrics: str,
    waveform: torch.Tensor,
    recording_identity: dict | None = None,
) -> tuple[str, str, str]:
    """Deterministic key: lyric hash, audio hash, and recording/version hash."""
    text_key = hashlib.sha256(lyrics.encode("utf-8")).hexdigest()
    audio_key = hashlib.sha256(
        waveform.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()
    identity_key = result_cache.identity_digest(recording_identity or {})
    return (text_key, audio_key, identity_key)


def _store_reconcile(key: tuple[str, str, str], value) -> None:
    with _reconcile_cache_lock:
        _reconcile_cache[key] = value
        # Bound the cache; dicts preserve insertion order, so evict the oldest.
        excess = len(_reconcile_cache) - _RECONCILE_CACHE_MAX
        if excess > 0:
            for k in list(_reconcile_cache)[:excess]:
                del _reconcile_cache[k]


def create_job() -> str:
    """Create a new processing job and return its ID."""
    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = ProcessingResult(
        id=job_id,
        status=ProcessingStatus.PENDING,
    )
    return job_id


def get_job(job_id: str) -> ProcessingResult | None:
    """Get a job by ID."""
    return _jobs.get(job_id)


def find_job_by_recording(
    recording_id: str,
    *,
    scope: str | None = None,
) -> ProcessingResult | None:
    """The owner-scoped in-flight search job for a recording id, if any."""
    recording_id = (recording_id or "").strip()
    if not recording_id or not scope:
        return None
    with _recording_jobs_lock:
        entry = _recording_jobs.get((scope, recording_id))
    return _jobs.get(entry[0]) if entry else None


def get_cached_result_by_recording(
    recording_id: str, *, scope: str | None = None
) -> dict | None:
    """Return an indexed result only in its exact/authorized shared scope."""
    return result_cache.lookup_recording(recording_id, scope=scope)


def _reuse_running_recording_job(
    recording_id: str,
    cache_key: str,
    *,
    scope: str | None = None,
) -> ProcessingResult | None:
    """Reuse the in-flight job for the same recording and pipeline input.

    Returns ``None`` when nothing is running for the id, the input changed
    (different lyrics/sentences/settings hash to a different cache key), or the
    running job already failed and a retry is warranted.
    """
    if not recording_id or not scope:
        return None
    with _recording_jobs_lock:
        entry = _recording_jobs.get((scope, recording_id))
    if entry is None or entry[1] != cache_key:
        return None
    job = _jobs.get(entry[0])
    if job is None or job.status == ProcessingStatus.FAILED:
        return None
    return job


def _is_non_acoustic_row(row: dict) -> bool:
    """Whether a word row's timings carry no acoustic evidence (R6.4)."""
    if row.get("synthetic") or row.get("non_acoustic"):
        return True
    provenance = row.get("provenance")
    return isinstance(provenance, dict) and bool(provenance.get("non_acoustic"))


def _confidence_summary(word_timings: list[dict], degraded: list[str]) -> dict:
    """Summarize only evidence that the alignment stages actually produced.

    Missing confidence is intentionally not converted into a high score. This
    keeps heuristic and degraded outputs visibly distinct in the client.
    """
    scores = []
    uncertainties = []
    experts: set[str] = set()
    for timing in word_timings:
        if timing.get("confidence") is not None:
            with contextlib.suppress(TypeError, ValueError):
                scores.append(float(timing["confidence"]))
        if timing.get("uncertainty_ms") is not None:
            with contextlib.suppress(TypeError, ValueError):
                uncertainties.append(float(timing["uncertainty_ms"]))
        for expert in timing.get("source_experts") or []:
            if expert:
                experts.add(str(expert))

    summary: dict = {
        "words": len(word_timings),
        "scored_words": len(scores),
        "degraded": list(degraded),
        "source_experts": sorted(experts),
    }
    if scores:
        summary["confidence"] = max(0.0, min(1.0, sum(scores) / len(scores)))
    if uncertainties:
        summary["uncertainty_ms"] = sum(uncertainties) / len(uncertainties)
    score = summary.get("confidence")
    if score is None:
        summary["confidence_level"] = "unknown"
    elif score >= 0.8 and not degraded:
        summary["confidence_level"] = "high"
    elif score >= 0.55 and len(degraded) <= 1:
        summary["confidence_level"] = "medium"
    else:
        summary["confidence_level"] = "low"
    summary["uncertain_words"] = sum(
        1 for timing in word_timings if timing.get("uncertainty_ms") is not None
    )
    summary["synthetic_words"] = sum(
        1 for timing in word_timings if _is_non_acoustic_row(timing)
    )
    # Heuristic confidence provenance (R6.6): say where the confidence
    # numbers come from instead of letting heuristics pass as model scores.
    if scores:
        summary["confidence_provenance"] = "aligner_scores"
    elif any(
        _is_non_acoustic_row(timing)
        or timing.get("source_experts")
        or timing.get("uncertainty_ms") is not None
        for timing in word_timings
    ):
        summary["confidence_provenance"] = "heuristic_labels"
    else:
        summary["confidence_provenance"] = "unknown"
    return summary


def update_job(job_id: str, **kwargs):
    """Update a job's fields synchronously."""
    job = _jobs.get(job_id)
    if job:
        for key, value in kwargs.items():
            setattr(job, key, value)


def _record_stage(timings: dict[str, int] | None, name: str, start: float) -> None:
    """Record elapsed milliseconds and a bounded process-local histogram."""
    elapsed_s = max(0.0, time.monotonic() - start)
    from .. import metrics

    metrics.observe_stage(name, elapsed_s)
    if timings is not None:
        timings[name] = int(elapsed_s * 1000)


def _heuristic_align(
    waveform: torch.Tensor,
    transcript: str,
    sample_rate: int = 16000,
) -> list[dict]:
    """Reject the removed full-mix heuristic instead of silently using it."""
    raise RuntimeError(
        "Full-mix heuristic alignment is disabled; vocal separation is required"
    )


def _refine_sentences_to_words(
    sentences: list[dict],
) -> list[dict]:
    """Reject the removed synthetic sentence fallback instead of using it."""
    raise RuntimeError(
        "Synthetic sentence refinement is disabled; vocal-only alignment is required"
    )


def _normalise_sentence_window(
    start_ms: int | float, end_ms: int | float
) -> tuple[int, int, bool]:
    """Return finite ordered ``(lo, hi)`` bounds and a correction flag.

    Non-finite windows are rejected explicitly (R6.6). A reversed window is
    clamped into its own ``[min, max]`` span and flagged, so the correction is
    recorded instead of emitting reversed or out-of-window spans.
    """
    try:
        start = float(start_ms)
        end = float(end_ms)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid sentence window bounds: {start_ms!r}..{end_ms!r}"
        ) from exc
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError(
            f"non-finite sentence window bounds: {start_ms!r}..{end_ms!r}"
        )
    lo, hi = int(min(start, end)), int(max(start, end))
    return lo, hi, end < start


def _even_in_window(
    words: list[str],
    start_ms: int,
    end_ms: int,
) -> list[dict]:
    """Evenly distribute a sentence's words within its own time window.

    Every row is explicitly labelled non-acoustic/degraded (R6.4): a short
    supplied-window interpolation is never presented as acoustic alignment.
    """
    from .aligner import synthetic_timing_row

    lo, hi, reversed_window = _normalise_sentence_window(start_ms, end_ms)
    if not words:
        return []
    word_segment = (hi - lo) / len(words)
    out = []
    for i, word in enumerate(words):
        w_start = int(lo + i * word_segment)
        w_end = int(lo + (i + 1) * word_segment) if i < len(words) - 1 else hi
        out.append(
            synthetic_timing_row(
                word,
                w_start,
                w_end,
                source="even_window_interpolation",
                provenance={
                    "window_ms": [lo, hi],
                    "window_corrected": reversed_window,
                    "interpolation": "even_within_supplied_window",
                },
            )
        )
    return out


def _skip_dense_refine_enabled() -> bool:
    """Whether the (default-off) word-dense sentence refine skip is on."""
    return skip_dense_refine_enabled()


def _sentences_are_word_dense(sentences: list[dict]) -> bool:
    """Whether sentences are already word-dense with tiny timing gaps.

    "Word-dense" means few words per sentence window (on average), and "tiny
    gaps" means the pauses between consecutive sentence windows are small. When
    both hold, the sentence timings are already tight and the per-sentence
    aligner refinement has little headroom to improve on, so it can be skipped.
    """
    counts = [len(s["text"].split()) for s in sentences if s["text"].strip()]
    if not counts:
        return False
    if sum(counts) / len(counts) >= dense_max_words():
        return False
    gaps = [
        b["start_ms"] - a["end_ms"]
        for a, b in zip(sentences, sentences[1:], strict=False)
    ]
    return not (gaps and sum(gaps) / len(gaps) > dense_gap_max_ms())


def _accepts_explicit_keyword(callable_obj, keyword: str) -> bool:
    """Whether a callable explicitly declares a keyword integration seam.

    Older injected aligners often accept ``**kwargs`` only to ignore optional
    metadata. Treating that as support for the new artifact seam would make
    those legacy adapters unexpectedly require vocal separation.
    """
    try:
        parameter = inspect.signature(callable_obj).parameters.get(keyword)
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind != inspect.Parameter.POSITIONAL_ONLY


def _method_accepts(aligner, method_name: str, keyword: str) -> bool:
    method = getattr(aligner, method_name, None)
    return callable(method) and _accepts_explicit_keyword(method, keyword)


def _separated_kwargs(
    callable_obj,
    pre_separated: "PreSeparatedAudio | None",
    job_artifacts: AudioJobArtifacts | None,
) -> dict:
    """Pass only explicitly supported per-job artifact keywords."""
    kwargs = {}
    if pre_separated is not None and _accepts_explicit_keyword(
        callable_obj, "pre_separated"
    ):
        kwargs["pre_separated"] = pre_separated
    if job_artifacts is not None and _accepts_explicit_keyword(
        callable_obj, "job_artifacts"
    ):
        kwargs["job_artifacts"] = job_artifacts
    return kwargs


def _pre_separated_sentence_window(
    source: "PreSeparatedAudio",
    start_ms: int | float,
    end_ms: int | float,
    waveform_length: int,
    sample_rate: int,
) -> "PreSeparatedAudio":
    """Carry the validated full-stem proof onto the corresponding window view."""
    from . import separator as separator_mod

    lo, hi, reversed_window = _normalise_sentence_window(start_ms, end_ms)
    if reversed_window:
        raise ValueError("cannot create a vocal window from reversed sentence bounds")
    start_sample = max(0, int(lo / 1000 * sample_rate))
    end_sample = min(waveform_length, int(hi / 1000 * sample_rate))
    window = source.waveform[start_sample:end_sample]
    if end_sample <= start_sample or window.numel() == 0:
        raise ValueError("cannot create an empty pre-separated sentence window")
    # PreSeparatedAudio intentionally has no public constructor for raw tensors.
    # Reusing the private proof is safe here: `source` is already a validated stem
    # from this same job, and `window` is only a view of that stem.
    return separator_mod.PreSeparatedAudio(
        waveform=window,
        sample_rate=source.sample_rate,
        source_content_hash=source.source_content_hash,
        separation_config_key=source.separation_config_key,
        job_id=source.job_id,
        _proof=separator_mod._PRESEPARATED_PROOF,
    )


def _decode_loader_compat_lock() -> asyncio.Lock:
    """Return the legacy-loader override lock for the current event loop."""
    loop = asyncio.get_running_loop()
    key = id(loop)
    with _decode_loader_compat_locks_guard:
        lock = _decode_loader_compat_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _decode_loader_compat_locks[key] = lock
        return lock


async def _decode_job_audio(
    job_artifacts: AudioJobArtifacts,
    file_bytes: bytes,
    sample_rate: int,
) -> torch.Tensor:
    """Decode through the per-job cache, retaining the historical test seam."""
    if load_audio is _DEFAULT_PIPELINE_LOAD_AUDIO:
        return await asyncio.to_thread(job_artifacts.decode, file_bytes, sample_rate)

    # A few callers replace pipeline.load_audio directly. Keep that internal
    # seam working while routing the result through AudioJobArtifacts.decode.
    # The lock is only used for this explicit override path; normal jobs still
    # decode concurrently through audio.py's bounded executor.
    async with _decode_loader_compat_lock():
        original_loader = audio_mod.load_audio
        audio_mod.load_audio = load_audio
        try:
            return await asyncio.to_thread(
                job_artifacts.decode, file_bytes, sample_rate
            )
        finally:
            audio_mod.load_audio = original_loader


def _prepare_sentence_segments(
    waveform: torch.Tensor,
    sentences: list[dict],
    sample_rate: int,
) -> list[tuple]:
    """Extract and clamp every sentence's audio segment up front (CPU work).

    This is the "batching" of the extraction step of T3.3: all slicing and
    boundary clamping happens here, before any GPU inference, so the GPU lease
    (once a lease exists) is held only for pure alignment. Each returned tuple
    is either ``(words, segment_tensor, start_ms, end_ms, None)`` for a segment
    that should be aligned, or ``(words, None, start_ms, end_ms, even_timings)``
    for a segment too short to align (its timings are precomputed by even
    distribution). Ordering matches the input so results line up 1:1.
    """
    prepared: list[tuple] = []
    for sent in sentences:
        words_text = sent["text"].strip().split()
        if not words_text:
            continue
        start_ms = sent["start_ms"]
        end_ms = sent["end_ms"]
        lo, hi, reversed_window = _normalise_sentence_window(start_ms, end_ms)
        start_sample = max(0, int(lo / 1000 * sample_rate))
        end_sample = min(waveform.shape[0], int(hi / 1000 * sample_rate))
        if (
            reversed_window
            or end_sample <= start_sample
            or end_sample - start_sample < sample_rate // 10
        ):
            # Too short, or a corrected (reversed) window the acoustic path
            # cannot trust: use the explicitly non-acoustic even path.
            prepared.append(
                (words_text, None, start_ms, end_ms, _even_in_window(words_text, start_ms, end_ms))
            )
        else:
            prepared.append((words_text, waveform[start_sample:end_sample], start_ms, end_ms, None))
    return prepared


def _align_sentence_segments(
    waveform: torch.Tensor,
    sentences: list[dict],
    sample_rate: int = 16000,
    prepared: list[tuple] | None = None,
    pre_separated: "PreSeparatedAudio | None" = None,
    job_artifacts: AudioJobArtifacts | None = None,
    aligner=None,
) -> list[dict]:
    """Refine sentence-level timings using forced alignment on each audio segment.

    This is an improved version of _refine_sentences_to_words that uses the
    forced aligner on each sentence's audio slice for better word-level accuracy.

    Fails if the vocal-only aligner is unavailable. Short, explicitly timed
    sentence windows may still use their supplied window for interpolation.

    All per-sentence extraction (slicing, clamping) is done in a CPU pass
    before any GPU inference, so the aligner only ever sees ready audio and
    the GPU lease is held purely for alignment, never for slicing.

    Args:
        waveform: Full audio waveform (1-D tensor at sample_rate Hz).
        sentences: List of dicts with 'text', 'start_ms', 'end_ms'.
        sample_rate: Audio sample rate.

    Returns:
        List of dicts with 'word', 'start_ms', 'end_ms', globally offset.
    """
    try:
        from .aligner import get_aligner, merge_provenance
        aligner = aligner if aligner is not None else get_aligner()
    except Exception as exc:
        raise RuntimeError(
            "Vocal-only sentence alignment is unavailable; refusing to align "
            "the full mix"
        ) from exc

    # Phase 1 (CPU): extract and clamp every segment before touching the GPU.
    prepared = prepared if prepared is not None else _prepare_sentence_segments(
        waveform, sentences, sample_rate
    )

    # Phase 2 (GPU): align all eligible pre-extracted segments in one call when
    # the current Qwen API supports it. Keep short/supplied-timing segments in their
    # original positions so word order and sentence timing remain unchanged.
    results = []
    eligible: list[tuple[torch.Tensor, str]] = []
    pre_separated_segments: list = []
    for words_text, segment, start_ms, end_ms, even_timings in prepared:
        if even_timings is not None:
            continue
        eligible.append((segment, " ".join(words_text)))
        if pre_separated is not None:
            pre_separated_segments.append(
                _pre_separated_sentence_window(
                    pre_separated,
                    start_ms,
                    end_ms,
                    waveform.shape[0],
                    sample_rate,
                )
            )
    aligned: list[list[dict]] = []
    if eligible:
        try:
            batch_with_pre_separated = _method_accepts(
                aligner, "align_batch", "pre_separated_segments"
            )
            if hasattr(aligner, "align_batch") and (
                pre_separated is None or batch_with_pre_separated
            ):
                kwargs = {}
                if pre_separated is not None:
                    kwargs["pre_separated_segments"] = pre_separated_segments
                    if _method_accepts(aligner, "align_batch", "job_artifacts"):
                        kwargs["job_artifacts"] = job_artifacts
                aligned = aligner.align_batch(eligible, sample_rate, **kwargs)
            else:
                aligned = []
                for index, (segment, text) in enumerate(eligible):
                    kwargs = _separated_kwargs(
                        aligner.align,
                        pre_separated_segments[index]
                        if pre_separated is not None
                        else None,
                        job_artifacts,
                    )
                    aligned.append(aligner.align(segment, text, sample_rate, **kwargs))
        except Exception as e:
            raise RuntimeError(
                "Vocal-only sentence alignment failed; refusing to use full-mix "
                "timings"
            ) from e

    aligned_iter = iter(aligned)
    for _words_text, _segment, sent_start_ms, sent_end_ms, even_timings in prepared:
        if even_timings is not None:
            results.extend(even_timings)
            continue
        segment_words = next(aligned_iter, [])
        if not segment_words:
            raise RuntimeError(
                "Vocal-only sentence alignment returned no timings; refusing "
                "to fabricate full-mix timings"
            )
        # Offset word timings by the sentence window start and clamp within
        # the window. The aligner has no notion of the user's sentence
        # boundaries, so it can place the first or last word slightly outside
        # [lo, hi]. The user's timings are authoritative here, so keep the
        # words inside the window; every correction is recorded (R6.6) and all
        # aligner uncertainty/provenance evidence is retained (R6.4).
        lo, hi, window_corrected = _normalise_sentence_window(
            sent_start_ms, sent_end_ms
        )
        previous_end: int | None = None
        for sw in segment_words:
            row = dict(sw)
            raw_start = sw.get("start_ms", 0)
            raw_end = sw.get("end_ms", raw_start)
            w_start = lo + int(raw_start)
            w_end = lo + int(raw_end)
            corrections: list[str] = []
            if w_end < w_start:
                w_start, w_end = w_end, w_start
                corrections.append("reversed_span")
            start = max(lo, min(w_start, hi))
            end = max(start, min(w_end, hi))
            if start != w_start or end != w_end:
                corrections.append("window_clamp")
            if previous_end is not None and start < previous_end:
                start = previous_end
                end = max(end, start)
                corrections.append("monotonic_clamp")
            start = min(start, hi)
            end = min(end, hi)
            if end < start:
                end = start
            if end == start and lo < hi:
                # Keep a minimum 1 ms duration inside the window (R6.6).
                if end < hi:
                    end += 1
                else:
                    start -= 1
                corrections.append("minimum_duration")
            previous_end = end
            row["start_ms"] = start
            row["end_ms"] = end
            if corrections or window_corrected:
                row["was_clamped"] = True
                row["provenance"] = merge_provenance(
                    row.get("provenance"),
                    {
                        "boundary_correction": {
                            "kinds": corrections,
                            "to_ms": [start, end],
                        },
                        "window_ms": [lo, hi],
                        "window_corrected": window_corrected,
                    },
                )
            results.append(row)

    return results


def _reconcile_words(
    words: list[str],
    transcript: str,
    detected_language: str | None,
):
    """``lyric_check.reconcile`` with detected-language retention (R6.5).

    The same single ASR pass that produces the transcript provides the
    detected language; no second transcription is run for metadata. The
    ``detected_language`` parameter is additive on the reconciliation seam,
    so older signatures are tolerated while the shared module lands it.
    """
    from .lyric_check import reconcile

    kwargs: dict = {}
    try:
        params = inspect.signature(reconcile).parameters
    except (TypeError, ValueError):
        params = {}
    if detected_language and "detected_language" in params:
        kwargs["detected_language"] = detected_language
    return reconcile(words, transcript, **kwargs)


def _reconcile_lyrics(
    words: list[str],
    lyrics: str,
    waveform: torch.Tensor,
    sample_rate: int,
    timings: dict[str, int] | None = None,
    job_id: str | None = None,
    recording_identity: dict | None = None,
    provenance: dict | None = None,
) -> "Reconciliation | None":
    """Reconcile ``words`` against the audio, or return None when all match.

    Runs the ASR+reconcile pass and memoises its result per
    (lyrics, audio, recording/version identity) (T3.4). An identical retry of
    the same track reuses the cached result and skips the expensive ASR pass
    entirely. A return value of None means every lyric word is supported by the
    audio. The ASR pass also provides the detected language (R6.5): the
    same single pass is reused, no second transcription runs for metadata,
    and the language is recorded in ``provenance`` when supplied.
    """
    if not _check_lyrics():
        return None

    # Direct/test calls have no owning job; scope model ownership to a shared
    # anonymous holder so releases still work.
    owner = job_id or _ANON_JOB

    key = (
        _reconcile_key(lyrics, waveform, recording_identity)
        if reconcile_cache_enabled()
        else None
    )
    if key is not None:
        with _reconcile_cache_lock:
            cached = _reconcile_cache.get(key, _MISSING)
        if cached is not _MISSING:
            logger.info(
                "Reusing cached lyric reconciliation for this recording/version; "
                "skipping the ASR pass."
            )
            cached_result, cached_language = cast(
                "tuple[Reconciliation | None, str | None]", cached
            )
            if provenance is not None and cached_language:
                provenance.setdefault("detected_language", cached_language)
            return cached_result

    detected_language: str | None = None
    try:
        from .transcriber import get_transcriber

        _claim_loaded(owner, ["transcriber"])
        _asr_start = time.monotonic()
        transcription = get_transcriber().transcribe_result(waveform, sample_rate)
        _record_stage(timings, "asr", _asr_start)
        transcript = transcription.text
        detected_language = getattr(transcription, "language", None)
        if provenance is not None and detected_language:
            provenance.setdefault("detected_language", detected_language)
        _rec_start = time.monotonic()
        reconciliation = _reconcile_words(words, transcript, detected_language)
        _record_stage(timings, "reconcile", _rec_start)
        if reconciliation.unsung_runs:
            logger.warning(
                "Lyrics contain words the audio does not sing: %s",
                reconciliation.describe(),
            )
            result = reconciliation
        else:
            result = None
    except Exception as e:
        logger.warning("Could not verify lyrics against the audio: %s", e)
        return None
    finally:
        release_stage_models(keep=("aligner",), job_id=owner)

    if key is not None:
        _store_reconcile(key, (result, detected_language))
    return result


def _collapse_alignment_rows(
    rows: list[dict],
    plan: list,
    waveform: torch.Tensor,
    sample_rate: int,
) -> list[dict]:
    """Collapse aligner rows onto display tokens via the lattice plan (R6.1).

    ``collapse_alignment_timings`` declines to fabricate rows when the count
    is off. Instead of leaving pronunciation rows in the output or trusting a
    count-only match, route the rows through the aligner's explicit
    model/subword-to-display-token map onto the plan's pronunciation words,
    then collapse. Original spelling, order, repeated-token identity, and
    pronunciation paths come from the lattice; partial mappings keep their
    uncertainty labels (R6.2/R6.4).
    """
    from .aligner import Aligner
    from .lyric_lattice import alignment_words_for_plan, collapse_alignment_timings

    collapsed = collapse_alignment_timings(rows, plan)
    if collapsed is not rows:
        return collapsed
    spoken = alignment_words_for_plan(plan)
    total_ms = int(waveform.shape[-1] / sample_rate * 1000)
    mapped = Aligner._reconcile(rows, spoken, total_ms)
    collapsed = collapse_alignment_timings(mapped, plan)
    return collapsed if collapsed is not mapped else mapped


def _align_lyrics(
    waveform: torch.Tensor,
    lyrics: str,
    sample_rate: int = 16000,
    timings: dict[str, int] | None = None,
    job_id: str | None = None,
    reconciliation: "Reconciliation | None" = None,
    skip_reconcile: bool = False,
    provider_line_timings=None,
    recording_identity: dict | None = None,
    pre_separated: "PreSeparatedAudio | None" = None,
    job_artifacts: AudioJobArtifacts | None = None,
    aligner=None,
) -> tuple[list[dict], list[str], list[str]]:
    """Align user-supplied lyrics, skipping any lines the audio never sings.

    Lyrics sheets often carry an outro or an extra chorus that the released mix
    does not contain. A forced aligner cannot decline to place those words, so
    it wedges them in at the end and drags real words with them: on the sample
    song this alone accounted for most of the remaining error.

    So the audio is transcribed first, purely to find out which lyric words are
    actually sung, and only those are aligned. The unsung words are still
    emitted, marked, at plausible positions, because silently dropping a line
    of someone's lyrics would be worse than timing it approximately.

    Returns:
        The word timings, degraded-stage names, and human-readable notes about
        the input.
    """
    from .aligner import get_aligner
    from .lyric_check import redistribute
    from .lyric_lattice import (
        alignment_words_for_plan,
        build_alignment_plan,
        build_lattice,
    )

    words = lyrics.split()
    tokens = build_lattice(lyrics, source="input")
    aligner = aligner if aligner is not None else get_aligner()

    if not skip_reconcile:
        reconciliation = _reconcile_lyrics(
            words,
            lyrics,
            waveform,
            sample_rate,
            timings,
            job_id=job_id,
            recording_identity=recording_identity,
        )

    def align_with_provider_anchors(text: str) -> list[dict]:
        kwargs = _separated_kwargs(aligner.align, pre_separated, job_artifacts)
        if provider_line_timings:
            kwargs["soft_line_timings"] = provider_line_timings
        return aligner.align(waveform, text, sample_rate, **kwargs)

    if reconciliation is None:
        plan = build_alignment_plan(tokens)
        _align_start = time.monotonic()
        result = align_with_provider_anchors(" ".join(alignment_words_for_plan(plan)))
        result = _collapse_alignment_rows(result, plan, waveform, sample_rate)
        _record_stage(timings, "align", _align_start)
        return result, [], []

    sung_indices = [i for i, supported in enumerate(reconciliation.supported) if supported]
    sung_tokens = [tokens[i] for i in sung_indices]
    sung = reconciliation.supported_words
    if not sung:
        # Nothing matched at all, which means the check itself is untrustworthy
        # (wrong song, instrumental, or an ASR failure). Align everything and
        # say so rather than acting on a conclusion this weak.
        logger.warning("No lyric word matched the audio; aligning everything.")
        plan = build_alignment_plan(tokens)
        _align_start = time.monotonic()
        result = align_with_provider_anchors(" ".join(alignment_words_for_plan(plan)))
        result = _collapse_alignment_rows(result, plan, waveform, sample_rate)
        _record_stage(timings, "align", _align_start)
        return (
            result,
            [],
            ["Could not match the lyrics to the audio; timings may be unreliable."],
        )

    _align_start = time.monotonic()
    plan = build_alignment_plan(sung_tokens)
    timings_from_align = align_with_provider_anchors(" ".join(alignment_words_for_plan(plan)))
    timings_from_align = _collapse_alignment_rows(
        timings_from_align, plan, waveform, sample_rate
    )
    _record_stage(timings, "align", _align_start)
    note = (
        f"{reconciliation.unsung_count} of {len(words)} lyric words are not sung "
        "in this recording; they are timed by interpolation and flagged as unsung."
    )
    return redistribute(timings_from_align, reconciliation), [], [note]


def _check_lyrics() -> bool:
    """Whether to verify supplied lyrics against the audio before aligning."""
    return check_lyrics_enabled()


def _keep_models_loaded() -> bool:
    """Whether to keep every loaded pipeline model resident between jobs.

    Unloading everything after each job minimises VRAM but forces a reload on
    every request. On a card with sufficient headroom, keeping the transcriber,
    aligners, separator, and formatter warm avoids repeated allocation and
    compilation costs. Set TTML_FIXER_KEEP_MODELS_LOADED=false to restore the
    low-VRAM stage-release policy.
    """
    return keep_models_loaded()


def release_stage_models(
    *,
    keep: tuple[str, ...] = (),
    job_id: str | None = None,
) -> None:
    """Unload pipeline models that this job owns and no longer needs.

    By default this releases models between stages to minimize VRAM. When
    ``TTML_FIXER_KEEP_MODELS_LOADED`` is enabled, all pipeline singletons are
    treated as warm and this function becomes a no-op for model unloading.

    Per-job ownership (T2.1): a job only releases models it owns or reserved
    (tracked in ``_model_holders``), and a model is only unloaded when the last
    holder lets go. ``job B`` can therefore never unload ``job A``'s warm model,
    even when both run concurrently. When ``job_id`` is omitted (single job /
    direct calls) it releases any model that has no other holder, preserving the
    previous ``keep=()`` contract.

    Args:
        keep: Stage names ("transcriber", "aligner", "separator", "ctc") to leave
            loaded for the calling job.
        job_id: The owning job, used to scope releases. When omitted, releases
            models with no remaining holder (safe for single-job use).
    """
    from . import aligner as aligner_mod
    from . import ctc_aligner as ctc_mod
    from . import separator as separator_mod
    from . import transcriber as transcriber_mod

    singletons = {
        "transcriber": getattr(transcriber_mod, "_transcriber", None),
        "aligner": getattr(aligner_mod, "_aligner", None),
        "separator": getattr(separator_mod, "_separator", None),
        "ctc": getattr(ctc_mod, "_ctc_aligner", None),
    }

    # A 4090-class deployment can keep the pipeline warm. Apply this centrally
    # so older stage-transition call sites that pass ``keep=()`` cannot unload
    # a model unexpectedly when the resident policy is enabled.
    if _keep_models_loaded():
        keep = tuple(singletons)

    for name, instance in singletons.items():
        with _holders_lock:
            holders = _model_holders.setdefault(name, set())
            if name in keep:
                # A kept model remains loaded, but the completed stage no
                # longer needs a per-job ownership claim. Drop it so resident
                # mode does not accumulate one holder per job.
                if job_id is not None:
                    holders.discard(job_id)
                continue
            if job_id is None:
                # Single-job / direct call: release only models nobody else
                # relies on, so we never tear down another job's warm model.
                if holders or instance is None:
                    continue
                may_unload = getattr(instance, "_loaded", False)
            else:
                if job_id not in holders:
                    # We don't own it (another job loaded or reserved it); leave
                    # it alone. This is the critical concurrent-job guard.
                    continue
                holders.discard(job_id)
                # Keep the last-holder check and unload under the same lock as
                # reservations. Otherwise a new job could reserve the model
                # after this check but before unload() and still lose the race.
                may_unload = not holders and instance is not None and getattr(instance, "_loaded", False)

            if may_unload and instance is not None:
                logger.info("Releasing %s model to free VRAM", name)
                try:
                    instance.unload()
                except Exception as e:  # pragma: no cover - best-effort cleanup
                    logger.warning("Failed to unload %s: %s", name, e)
    gpu_guard.release()


async def process_audio(
    file_bytes: bytes,
    lyrics: str | None = None,
    sentences: list[dict] | None = None,
    context: TrackContext | None = None,
) -> ProcessingResult:
    """Run the full processing pipeline on uploaded audio.

    Supports three input modes:
    1. Audio only -> full ASR + alignment + TTML
    2. Audio + unsynced lyrics -> skip ASR, align words to audio + TTML
    3. Audio + sentence-synced lyrics -> refine sentence timings to word-level + TTML

    Args:
        file_bytes: Raw audio file bytes (mp3, wav, etc.).
        lyrics: Optional user-provided lyrics text (unsynchronized).
        sentences: Optional list of {"text": "...", "start_ms": N, "end_ms": N}.

    Returns:
        ProcessingResult with TTML output.
    """
    job_id = create_job()
    degraded: list[str] = []
    notes: list[str] = []
    timings_ms: dict[str, int] = {}
    cache_identity = _cache_recording_identity(context)
    recording_identity: dict = {"decision": "unchecked", "reasons": ["no_track_context"]}
    provenance = {
        "track_context": context.model_dump(mode="json", by_alias=True, exclude_none=True)
        if context else {},
        "spotify_content_used_as_model_input": False,
        "source_line_count": len(context.source_lines) if context else 0,
        "source_lines_preserved": bool(context and context.source_lines),
        "source_lines_actionable": bool(context and context.source_lines),
        "source_lines": [dict(line) for line in context.source_lines] if context else [],
    }

    provider_resolution = None
    provider_line_timings = None
    if not lyrics and not sentences:
        provider_resolution = await _resolve_provider_lyrics(context)
        if provider_resolution:
            consensus = provider_resolution["consensus"]
            provenance["provider_consensus"] = {
                "decision": consensus.decision,
                "reason": consensus.reason,
                "selected_provider": consensus.selected.provider if consensus.selected else None,
                "selected_provider_id": consensus.selected.provider_id if consensus.selected else None,
                "disputed_spans": sum(1 for span in consensus.spans if span.disputed),
            }
            if provider_resolution["lyrics"]:
                lyrics = provider_resolution["lyrics"]
                selected = consensus.selected
                provider_line_timings = list(selected.lines or []) if selected else None
                provenance["lyrics_source"] = "authorized_provider"
                provenance["provider_soft_line_timing_count"] = len(provider_line_timings or [])
            else:
                notes.append(
                    "Provider lyric candidates disagreed or failed identity checks; "
                    "using singing ASR instead."
                )
    # Line breaks the user wrote are the best possible guide to lyric phrasing,
    # so keep the original text around for the formatter. In sentence mode the
    # segment texts carry the same information.
    source_lyrics = lyrics or ""
    if sentences:
        source_lyrics = "\n".join(s["text"] for s in sentences)

    # Bound concurrent jobs to TTML_FIXER_MAX_CONCURRENT_JOBS (default 2).
    # Extra jobs queue here; while queued they sit at PENDING and the plugin's
    # status polling sees that. The GPU lease then serialises actual inference
    # so up to N jobs overlap their CPU/IO stages with the running job's GPU.
    async with _job_semaphore():
        job_artifacts = AudioJobArtifacts(job_id)
        try:
            # Stage 0: Load audio (CPU; no lease). The job cache owns the one
            # decoded waveform for all later stages and closes at job teardown.
            update_job(job_id, status=ProcessingStatus.TRANSCRIBING)
            _decode_start = time.monotonic()
            waveform = await _decode_job_audio(job_artifacts, file_bytes, 16000)
            _record_stage(timings_ms, "decode", _decode_start)

            observed_duration_ms = round(get_audio_duration(waveform, 16000) * 1000)
            recording_identity = _recording_identity(
                context,
                observed_duration_ms=observed_duration_ms,
            )
            provenance["recording_identity"] = recording_identity
            if recording_identity.get("decision") == "reject":
                raise ValueError(
                    "Recording identity rejected before alignment: "
                    + ", ".join(recording_identity.get("reasons", []))
                )

            # Stage 1: Determine transcript and alignment strategy
            if sentences:
                # Mode 3: sentence-synced lyrics -> refine to word-level.
                # Every GPU model this touches (aligner, and inside it the
                # separator/cross-check) runs under one GPU lease; all the
                # per-sentence slicing was already hoisted into the CPU pass.
                logger.info(f"Refining {len(sentences)} sentence timings to word-level for job {job_id}")
                # Sentence slicing/clamping is CPU-only work. Do it before the
                # lease so queued jobs do not hold the GPU slot while preparing
                # their inputs.
                prepared = await asyncio.to_thread(
                    _prepare_sentence_segments, waveform, sentences, 16000
                )
                transcript = " ".join(s["text"] for s in sentences)
                update_job(job_id, status=ProcessingStatus.ALIGNING)
                try:
                    # Reserve every singleton this helper may touch before the
                    # GPU lease. The aligner can load separator/CTC helpers
                    # internally, so claiming only the top-level aligner leaves
                    # the same unload race for those auxiliary models.
                    _claim_loaded(job_id, ["aligner", "separator", "ctc"])
                    from .aligner import get_aligner

                    aligner = get_aligner()
                    _refine_start = time.monotonic()
                    async with lease.gpu_lease("refine"):
                        pre_separated = None
                        if any(item[4] is None for item in prepared) and (
                            _method_accepts(
                                aligner, "align_batch", "pre_separated_segments"
                            )
                            or _method_accepts(aligner, "align", "pre_separated")
                        ):
                            pre_separated = await asyncio.to_thread(
                                job_artifacts.separate_vocals, waveform, 16000
                            )
                        word_timings = await asyncio.to_thread(
                            _align_sentence_segments,
                            waveform,
                            sentences,
                            16000,
                            prepared,
                            pre_separated=pre_separated,
                            job_artifacts=job_artifacts,
                            aligner=aligner,
                        )
                    _record_stage(timings_ms, "refine", _refine_start)
                except Exception as e:
                    logger.error(
                        "Segment vocal-only alignment failed; refusing full-mix "
                        "fallback: %s",
                        e,
                    )
                    raise
            elif lyrics:
                # Mode 2: unsynced lyrics -> align to audio. Reconciliation is
                # a short ASR pass, while the result matching and lattice work
                # are CPU-bound. Keep separate leases so another job can use
                # the GPU between those model stages.
                transcript = lyrics.strip()
                logger.info(f"Using provided lyrics for job {job_id}")
                update_job(job_id, status=ProcessingStatus.ALIGNING)
                logger.info(f"Aligning transcript for job {job_id}")
                try:
                    reconciliation = None
                    async with lease.gpu_lease("lyrics-reconcile"):
                        reconciliation = await asyncio.to_thread(
                            _reconcile_lyrics,
                            transcript.split(),
                            transcript,
                            waveform,
                            16000,
                            timings_ms,
                            job_id,
                            recording_identity=cache_identity,
                            provenance=provenance,
                        )
                    _align_start = time.monotonic()
                    _claim_loaded(job_id, ["aligner", "separator", "ctc"])
                    from .aligner import get_aligner

                    aligner = get_aligner()
                    async with lease.gpu_lease("lyrics-align"):
                        pre_separated = None
                        if _method_accepts(aligner, "align", "pre_separated"):
                            pre_separated = await asyncio.to_thread(
                                job_artifacts.separate_vocals, waveform, 16000
                            )
                        word_timings, extra, found = await asyncio.to_thread(
                            _align_lyrics,
                            waveform,
                            transcript,
                            16000,
                            timings_ms,
                            job_id,
                            reconciliation,
                            True,
                            provider_line_timings,
                            recording_identity=cache_identity,
                            pre_separated=pre_separated,
                            job_artifacts=job_artifacts,
                            aligner=aligner,
                        )
                    _record_stage(timings_ms, "align", _align_start)
                    degraded.extend(extra)
                    notes.extend(found)
                except Exception as e:
                    logger.error(
                        "Vocal-only alignment failed; refusing full-mix heuristic "
                        "fallback: %s",
                        e,
                    )
                    raise
            else:
                # Mode 1: audio only -> transcribe then align. Two distinct GPU
                # stages, each taking the lease separately so another job can
                # grab the GPU in between.
                logger.info(f"Transcribing audio for job {job_id}")
                detected_language = None
                try:
                    from .transcriber import get_transcriber
                    transcriber = get_transcriber()
                    _claim_loaded(job_id, ["transcriber"])
                    _asr_start = time.monotonic()
                    async with lease.gpu_lease("asr"):
                        transcription = await asyncio.to_thread(
                            transcriber.transcribe_result, waveform
                        )
                    transcript = transcription.text
                    detected_language = transcription.language
                    if detected_language:
                        provenance["detected_language"] = detected_language
                        logger.info(
                            "Qwen ASR detected %s for job %s.",
                            detected_language,
                            job_id,
                        )
                    _record_stage(timings_ms, "asr", _asr_start)
                except Exception as e:
                    logger.error(f"Audio-only transcription failed: {e}")
                    raise TranscriptionUnavailableError(
                        "Audio-only processing requires a working transcription "
                        "stage; refusing to align or render a placeholder as lyrics"
                    ) from e

                if not transcript.split():
                    raise TranscriptionUnavailableError(
                        "Transcription produced no lyrics for this audio; "
                        "nothing acoustic to align"
                    )

                update_job(job_id, status=ProcessingStatus.ALIGNING)
                logger.info(f"Aligning transcript for job {job_id}")
                try:
                    from .aligner import get_aligner
                    aligner = get_aligner()
                    _claim_loaded(job_id, ["aligner", "separator", "ctc"])
                    _align_start = time.monotonic()
                    async with lease.gpu_lease("align"):
                        pre_separated = None
                        if _method_accepts(aligner, "align", "pre_separated"):
                            pre_separated = await asyncio.to_thread(
                                job_artifacts.separate_vocals, waveform, 16000
                            )
                        align_kwargs = _separated_kwargs(
                            aligner.align, pre_separated, job_artifacts
                        )
                        word_timings = await asyncio.to_thread(
                            aligner.align,
                            waveform,
                            transcript,
                            16000,
                            detected_language,
                            **align_kwargs,
                        )
                    _record_stage(timings_ms, "align", _align_start)
                except Exception as e:
                    logger.error(
                        "Vocal-only alignment failed; refusing full-mix heuristic "
                        "fallback: %s",
                        e,
                    )
                    raise

            # R6.4: non-acoustic/degraded timings must be explicitly marked so
            # R5 caching can refuse to trust them and clients can show them as
            # degraded rather than as genuine alignment.
            non_acoustic_rows = sum(1 for wt in word_timings if _is_non_acoustic_row(wt))
            if non_acoustic_rows:
                if "synthetic_timings" not in degraded:
                    degraded.append("synthetic_timings")
                provenance["synthetic_timing_count"] = non_acoustic_rows
            provenance["non_acoustic_output"] = bool(non_acoustic_rows) or not word_timings
            if not word_timings:
                acoustic_evidence = "none"
            elif non_acoustic_rows == len(word_timings):
                acoustic_evidence = "synthetic"
            elif non_acoustic_rows:
                acoustic_evidence = "mixed"
            else:
                acoustic_evidence = "acoustic"
            provenance["acoustic_timing_evidence"] = acoustic_evidence

            # Stage 3: TTML formatting. The formatter has no GPU-resident model,
            # so release speech-stage models before rendering whenever resident
            # mode is disabled. The optional learned ranker is CPU-only. Only
            # this job's owned models are released.
            release_stage_models(keep=(), job_id=job_id)
            update_job(job_id, status=ProcessingStatus.FORMATTING)
            logger.info(f"Formatting TTML for job {job_id}")
            try:
                from .formatter import get_formatter
                formatter = get_formatter()
                _format_start = time.monotonic()
                ttml = await asyncio.to_thread(
                    formatter.format_ttml,
                    word_timings,
                    "Lyrics",
                    source_lyrics,
                    context.source_lines if context else None,
                )
                _record_stage(timings_ms, "format", _format_start)
            except Exception as e:
                logger.warning(f"Formatter unavailable, using gap grouping: {e}")
                degraded.append("formatting")
                # format_ttml already falls back internally, so reaching here means
                # something unexpected broke. Render deterministically rather than
                # failing the job: the timings are the valuable part.
                from .formatter import group_by_gaps, group_by_source_lines, render_ttml

                _format_start = time.monotonic()
                lines = group_by_source_lines(
                    word_timings,
                    source_lyrics,
                    context.source_lines if context else None,
                )
                provenance["source_lines_actionable"] = bool(lines)
                ttml = render_ttml(lines or group_by_gaps(word_timings))
                _record_stage(timings_ms, "format", _format_start)

            # Done
            words = [
                WordTiming(
                    **{
                        **wt,
                        "is_sung": wt.get("is_sung", not wt.get("unsung", False)),
                        "token_state": wt.get(
                            "token_state", "unsung" if wt.get("unsung") else "sung"
                        ),
                    }
                )
                for wt in word_timings
            ]
            completion_fields: dict = {}
            if "non_acoustic" in ProcessingResult.model_fields:
                # Typed result-level flag (R6.4) for R5 trusted-cache rules.
                completion_fields["non_acoustic"] = provenance["non_acoustic_output"]
            update_job(
                job_id,
                status=ProcessingStatus.COMPLETED,
                ttml_content=ttml,
                words=words,
                degraded=degraded,
                notes=notes,
                timings_ms=timings_ms,
                provenance=provenance,
                confidence=_confidence_summary(word_timings, degraded),
                recording_identity=recording_identity,
                client_playback_offset_ms=context.client_playback_offset_ms if context else 0,
                **completion_fields,
            )
            for note in notes:
                logger.info("Job %s note: %s", job_id, note)
            if degraded:
                logger.warning(
                    "Job %s completed with degraded stages: %s. Timings from a "
                    "degraded alignment are evenly spaced, not true word timings.",
                    job_id,
                    ", ".join(degraded),
                )
            else:
                logger.info(f"Job {job_id} completed successfully")

        except Exception as e:
            logger.exception(f"Job {job_id} failed: {e}")
            update_job(job_id, status=ProcessingStatus.FAILED, error=str(e), timings_ms=timings_ms)
        finally:
            # Always hand VRAM back so an idle server never sits on the display
            # server's headroom, even when the job failed part-way through. The
            # large formatter is always released; the small speech models may stay
            # warm since the guard already protects the display reserve. Only this
            # job's models are released, never another job's warm models.
            try:
                keep = ("transcriber", "aligner", "separator", "ctc") if _keep_models_loaded() else ()
                release_stage_models(keep=keep, job_id=job_id)
            finally:
                job_artifacts.close()

    return _jobs[job_id]


async def process_from_search(
    query: str | None = None,
    duration_ms: int | None = None,
    lyrics: str | None = None,
    sentences: list[dict] | None = None,
    title: str | None = None,
    artist: str | None = None,
    artists: list[str] | None = None,
    album: str | None = None,
    spotify_uri: str | None = None,
    context: TrackContext | None = None,
    version_tags: list[str] | None = None,
    principal: str | None = None,
) -> ProcessingResult:
    """Search YouTube Music by track metadata, then run the full pipeline.

    The preferred input is the current track's title, artist, album, duration,
    and Spotify URI. ``query`` remains an optional compatibility fallback for
    older clients that only sent a free-text search string.

    The job is created synchronously and reported on immediately (status
    ``downloading``), then the download+process runs as a background task so
    the client can poll ``/api/status/{id}`` for progress.

    Args:
        query: Optional free-text fallback for older clients.
        duration_ms: Expected duration of the track in milliseconds. Used to
            reject wrong-version downloads. None skips verification.
        lyrics: Optional unsynced lyrics text.
        sentences: Optional sentence-level timings to refine.
        version_tags: Optional explicit recording-version labels for legacy
            callers that do not send a full ``TrackContext``.

    Returns:
        The job result (status ``downloading``); the client polls for completion.
    """
    context_title = title or (context.title if context else None)
    context_artists = list(artists or (context.artists if context else []))
    if artist and artist not in context_artists:
        context_artists.insert(0, artist)
    context_album = album or (context.album if context else None)
    context_duration_ms = duration_ms or (context.duration_ms if context else None)
    context_spotify_uri = spotify_uri or (context.spotify_uri if context else None)
    cache_identity = _cache_recording_identity(
        context,
        title=context_title,
        artists=context_artists,
        album=context_album,
        duration_ms=context_duration_ms,
        spotify_uri=context_spotify_uri,
        version_tags_override=version_tags,
    )
    search_query = query or " ".join(
        value for value in [context_title, *context_artists, context_album] if value
    )
    if not search_query:
        raise ValueError("track title or search query is required")

    def _pipeline_fingerprint() -> dict:
        try:
            return cache_identity_mod.pipeline_identity(
                runtime_device=_current_runtime_devices()
            )
        except Exception:
            # An invalid/unresolvable cache identity disables reuse, not work.
            logger.warning("Could not resolve pipeline cache identity", exc_info=True)
            return {
                "schema": {"cache_identity": 1, "pipeline": 4},
                "configuration": {"identity": "unresolved"},
                "models": {},
                "cacheable": False,
            }

    request_identity = cache_identity_mod.search_request_identity(
        owner=principal,
        query=search_query,
        recording_identity=cache_identity,
        lyrics=lyrics,
        sentences=sentences,
        source_lines=context.source_lines if context else None,
        lyrics_level=context.lyrics_level if context else None,
        locale=context.locale if context else None,
        provider_policy=cache_identity_mod.default_provider_policy(),
        pipeline=_pipeline_fingerprint(),
        private_input=True,
    )
    cache_scope = request_identity["scope"]
    work_key = request_identity["key"]
    recording_id = str(cache_identity.get("provider_recording_id") or "").strip()

    job_id = create_job()
    update_job(job_id, status=ProcessingStatus.DOWNLOADING)
    result = _jobs[job_id]

    # The pre-download key is only for owner-scoped in-flight coalescing. A
    # completed search result is looked up after download verifies its bytes.
    running = (
        _reuse_running_recording_job(recording_id, work_key, scope=cache_scope)
        if cache_scope is not None and recording_id
        else None
    )
    if running is not None:
        return running
    if cache_scope is not None and recording_id:
        with _recording_jobs_lock:
            _recording_jobs[(cache_scope, recording_id)] = (job_id, work_key)

    from . import downloader

    async def _run() -> None:
        workdir: Path | None = None
        try:
            async with _download_semaphore():
                _download_start = time.monotonic()
                audio_path, dl_seconds = await downloader.download_and_verify(
                    search_query,
                    context_duration_ms,
                    expected_title=context_title,
                    expected_artists=context_artists,
                    expected_album=context_album,
                    expected_isrc=context.isrc if context else None,
                    expected_version_tags=(
                        list(context.version_tags)
                        if context and context.version_tags
                        else version_tags
                    ),
                    spotify_uri=context_spotify_uri,
                )
                _record_stage(result.timings_ms, "download", _download_start)
                workdir = audio_path.parent
                logger.info(
                    "Downloaded %s in %.1fs, now checking verified-media cache",
                    audio_path.name,
                    dl_seconds,
                )
            file_bytes = await asyncio.to_thread(audio_path.read_bytes)
            source_identity = {
                "provider": "youtube_music",
                # The downloader API currently exposes no selected media ID;
                # the actual downloaded-byte hash is authoritative.
                "media_id": None,
                "content_sha256": hashlib.sha256(file_bytes).hexdigest(),
                "recording_id": recording_id or None,
                "spotify_uri": context_spotify_uri,
                "isrc": context.isrc if context else None,
                "version_tags": cache_identity.get("version_tags", []),
            }

            def _verified_identity() -> dict:
                return cache_identity_mod.verified_output_identity(
                    kind="search",
                    owner=principal,
                    scope=cache_scope,
                    source_identity=source_identity,
                    recording_identity=cache_identity,
                    lyrics=lyrics,
                    sentences=sentences,
                    source_lines=context.source_lines if context else None,
                    lyrics_level=context.lyrics_level if context else None,
                    locale=context.locale if context else None,
                    pipeline=_pipeline_fingerprint(),
                )

            output_identity = _verified_identity()
            lookup_ms = 0
            cached = None
            if output_identity.get("cacheable"):
                _lookup_start = time.perf_counter()
                cached = result_cache.get(
                    output_identity["key"],
                    scope=cache_scope,
                    identity=output_identity,
                )
                lookup_ms = int((time.perf_counter() - _lookup_start) * 1000)
            if cached is not None:
                try:
                    cached_result = ProcessingResult.model_validate(cached)
                except ValidationError:
                    logger.warning(
                        "Ignoring invalid cached processing result for %s",
                        output_identity["key"],
                    )
                    cached_result = None
                if cached_result is not None and cache_identity_mod.cache_eligibility(cached_result):
                    update_job(
                        job_id,
                        status=ProcessingStatus.COMPLETED,
                        ttml_content=cached_result.ttml_content,
                        words=cached_result.words,
                        degraded=cached_result.degraded,
                        notes=cached_result.notes,
                        error=None,
                        timings_ms={
                            "download": result.timings_ms.get("download", 0),
                            "cache_lookup": lookup_ms,
                        },
                        provenance={
                            **cached_result.provenance,
                            "source_identity": source_identity,
                        },
                        confidence=cached_result.confidence,
                        recording_identity=cached_result.recording_identity,
                        client_playback_offset_ms=(
                            context.client_playback_offset_ms if context else 0
                        ),
                    )
                    if recording_id:
                        result_cache.index_recording(
                            recording_id,
                            output_identity["key"],
                            scope=cache_scope,
                        )
                    return

            # Reuse the normal pipeline: it creates an internal implementation
            # job; the public search request keeps its original job ID.
            inner = await process_audio(file_bytes, lyrics, sentences, context=context)
            _timings = dict(inner.timings_ms)
            if "download" in result.timings_ms:
                _timings["download"] = result.timings_ms["download"]
            if output_identity.get("cacheable"):
                _timings["cache_lookup"] = lookup_ms
            provenance = {
                **inner.provenance,
                "source_identity": source_identity,
            }
            update_job(
                job_id,
                status=inner.status,
                ttml_content=inner.ttml_content,
                words=inner.words,
                degraded=inner.degraded,
                notes=inner.notes,
                error=inner.error,
                timings_ms=_timings,
                provenance=provenance,
                confidence=inner.confidence,
                recording_identity=inner.recording_identity,
                client_playback_offset_ms=(
                    context.client_playback_offset_ms
                    if context
                    else inner.client_playback_offset_ms
                ),
            )
            completed = _jobs[job_id]
            result_document = completed.model_dump(mode="json")
            if (
                completed.status == ProcessingStatus.COMPLETED
                and cache_identity_mod.cache_eligibility(result_document)
            ):
                # Model downloads can make immutable local revisions available
                # while the job runs; recompute only after work completes.
                final_identity = _verified_identity()
                if final_identity.get("cacheable"):
                    result_cache.put(
                        final_identity["key"],
                        result_document,
                        scope=cache_scope,
                        identity=final_identity,
                    )
                    if recording_id:
                        result_cache.index_recording(
                            recording_id, final_identity["key"], scope=cache_scope
                        )
        except Exception as e:
            logger.exception("process_from_search failed: %s", e)
            update_job(job_id, status=ProcessingStatus.FAILED, error=str(e))
        finally:
            if cache_scope is not None and recording_id:
                with _recording_jobs_lock:
                    key = (cache_scope, recording_id)
                    if _recording_jobs.get(key, ("", ""))[0] == job_id:
                        del _recording_jobs[key]
            if workdir is not None:
                await downloader.cleanup_dir(workdir)

    asyncio.create_task(_run())
    return result
