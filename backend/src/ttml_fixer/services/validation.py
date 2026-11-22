"""Request/input validation for the durable submission path (roadmap R3.2).

This module is the validation layer the submission service calls before a
request is admitted.  It validates:

* **title/context text** — lengths, control characters, NFC unicode
  normalization (``validate_search_request``);
* **finite ordered sentence windows** — ``start_ms <= end_ms``, finite
  (no NaN/inf, reusing the ``eval_v2``/pipeline lessons), ordered by start
  time, bounded count and total audio duration
  (``validate_sentence_windows``);
* **lyrics/token limits** — character, token and line caps, configurable
  through :class:`LimitConfig` (``validate_lyrics``);
* **upload containers** — magic-byte sniffing of supported audio containers,
  not just the declared MIME type (``validate_upload``);
* **raw request-body byte limits** — declared ``Content-Length`` checks and
  a streaming byte counter so an oversized multipart body is rejected before
  it is fully spooled (``check_content_length``, ``RequestBodyByteCounter``).

Design constraints
------------------

* **Stdlib-first and torch-free.**  The module body imports only the Python
  standard library so it can be imported by the admin/CLI path (and by the
  offline test guard) without a model stack.  ``ttml_fixer.config`` is
  imported lazily inside :func:`default_limits`.
* **Deterministic typed errors.**  Every rejection is a
  :class:`ValidationError` subclass carrying ``http_status``, ``code``, a
  safe ``public_message`` (fixed strings only — never paths, secrets, or
  raw input), and :meth:`ValidationError.as_response` for the JSON body
  ``{"detail", "code", "retry_after_s": null}``.  The HTTP layer maps the
  status codes; ``retry_after_s`` is always ``None`` here (429/503
  ``Retry-After`` hints belong to ``services.admission``).

Error map
---------

===================================== ==== =========================
Error                                 HTTP code
===================================== ==== =========================
``MalformedRequestError``             400  ``malformed_request``
``PayloadTooLargeError``              413  ``payload_too_large``
``UnsupportedMediaTypeError``         415  ``unsupported_media_type``
``UnprocessableRequestError``         422  ``unprocessable_request``
===================================== ==== =========================

Over-limit values (bytes, characters, tokens, counts, durations) raise
:class:`PayloadTooLargeError` (413); structurally malformed values raise
:class:`MalformedRequestError` (400); well-formed but semantically invalid
values (non-finite or unordered sentence windows) raise
:class:`UnprocessableRequestError` (422); unknown containers raise
:class:`UnsupportedMediaTypeError` (415).

``RequestBodyByteCounter`` streaming API
----------------------------------------

Exact members (the ASGI layer adapts ``http.request`` messages itself and
raises :class:`PayloadTooLargeError` on overflow):

* ``RequestBodyByteCounter(limit: int)`` — cap in bytes.
* ``limit: int`` — the configured cap.
* ``checked: int`` — cumulative bytes fed so far.
* ``feed(chunk: bytes) -> int`` — accumulate ``chunk`` and return the new
  total; raises :class:`PayloadTooLargeError` as soon as the cumulative size
  exceeds ``limit`` (before the full body has to be buffered).
* ``remaining: int`` — ``max(limit - checked, 0)``.

``check_content_length(declared, limit) -> int | None`` validates a raw
``Content-Length`` header value (``None``/``""`` means absent and returns
``None``), raises :class:`MalformedRequestError` for garbage/negative values
and :class:`PayloadTooLargeError` when the declared size exceeds ``limit``.
"""

from __future__ import annotations

import math
import struct
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LimitConfig",
    "MalformedRequestError",
    "MULTIPART_OVERHEAD_BYTES",
    "NormalizedSearchRequest",
    "PayloadTooLargeError",
    "RequestBodyByteCounter",
    "UnsupportedMediaTypeError",
    "UnprocessableRequestError",
    "UploadMeta",
    "ValidationError",
    "check_content_length",
    "default_body_limit",
    "default_limits",
    "validate_lyrics",
    "validate_search_request",
    "validate_sentence_windows",
    "validate_upload",
]

#: Multipart/form overhead (form fields, boundaries) allowed on top of the
#: upload byte cap for a raw request body (mirrors the ASGI body middleware).
MULTIPART_OVERHEAD_BYTES = 1024 * 1024


# ---------------------------------------------------------------------------
# Typed, client-safe errors
# ---------------------------------------------------------------------------


class ValidationError(Exception):
    """Base class for every structured validation rejection.

    ``public_message`` is a fixed safe string: it never embeds file paths,
    secrets, or raw client input.  ``as_response()`` is the documented JSON
    body shape; the HTTP layer adds no ``Retry-After`` for these errors.
    """

    http_status: int = 400
    code: str = "invalid_request"
    public_message: str = "The request is not valid."

    def __init__(self, public_message: str | None = None) -> None:
        self.public_message = public_message or self.public_message
        #: Validation errors never carry retry hints (admission owns those).
        self.retry_after_s: float | None = None
        super().__init__(self.public_message)

    def as_response(self) -> dict[str, Any]:
        """The documented JSON error body for this rejection."""
        return {
            "detail": self.public_message,
            "code": self.code,
            "retry_after_s": self.retry_after_s,
        }


class MalformedRequestError(ValidationError):
    """Structurally invalid request value (HTTP 400)."""

    http_status = 400
    code = "malformed_request"
    public_message = "The request is malformed."


class PayloadTooLargeError(ValidationError):
    """A configured size/count/duration cap was exceeded (HTTP 413)."""

    http_status = 413
    code = "payload_too_large"
    public_message = "The request exceeds the maximum allowed size."


class UnsupportedMediaTypeError(ValidationError):
    """The upload is not a supported audio container (HTTP 415)."""

    http_status = 415
    code = "unsupported_media_type"
    public_message = "The uploaded file is not a supported audio container."


class UnprocessableRequestError(ValidationError):
    """Well-formed value that is semantically invalid (HTTP 422)."""

    http_status = 422
    code = "unprocessable_request"
    public_message = "The request could not be processed as submitted."


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LimitConfig:
    """Configurable validation caps.

    The durable-admission caps mirror :mod:`ttml_fixer.config` (they are
    resolved there; kept here so one object describes every request bound).
    The text/lyrics/sentence caps are not deployment settings yet and use
    the module defaults; pass explicit values to override per deployment.

    ``max_request_body_bytes`` is derived from ``max_upload_bytes`` plus
    :data:`MULTIPART_OVERHEAD_BYTES` when left as ``None``.
    """

    # Mirrored durable/admission caps (owned by ttml_fixer.config).
    max_upload_bytes: int = 64 * 1024 * 1024
    max_decoded_seconds: float = 900.0
    max_queued_work: int = 100
    max_active_per_principal: int = 3
    max_subscribers: int = 1000
    queue_wait_deadline_s: int = 86400
    spool_max_bytes: int = 8 * 1024 * 1024 * 1024
    disk_reserve_bytes: int = 5 * 1024 * 1024 * 1024
    # Raw request-body bound (streamed; multipart overhead allowed).
    max_request_body_bytes: int | None = None
    # Search/title/context text bounds.
    max_query_chars: int = 1024
    max_title_chars: int = 512
    max_context_field_chars: int = 1024
    max_context_list_items: int = 32
    max_filename_chars: int = 255
    max_content_type_chars: int = 255
    # Lyrics bounds.
    max_lyrics_chars: int = 100_000
    max_lyric_tokens: int = 20_000
    max_lyric_lines: int = 10_000
    # Sentence-window bounds.
    max_sentence_windows: int = 5_000
    max_sentence_chars: int = 2_000
    max_window_span_ms: float = 900_000.0

    def __post_init__(self) -> None:
        if self.max_request_body_bytes is None:
            object.__setattr__(
                self,
                "max_request_body_bytes",
                int(self.max_upload_bytes) + MULTIPART_OVERHEAD_BYTES,
            )

    @property
    def max_body_bytes(self) -> int:
        """Plain alias for the streaming raw-body cap (middleware name)."""
        return int(self.max_request_body_bytes or 0)

    @classmethod
    def from_settings(cls, settings: Any) -> LimitConfig:
        """Build limits from resolved :mod:`ttml_fixer.config` settings.

        Only the caps that exist as deployment settings are read; the text
        and sentence caps keep their module defaults.
        """
        return cls(
            max_upload_bytes=int(settings.max_upload_bytes),
            max_decoded_seconds=float(settings.max_decoded_seconds),
            max_queued_work=int(settings.max_queued_work),
            max_active_per_principal=int(settings.max_active_per_principal),
            max_subscribers=int(settings.max_subscribers),
            queue_wait_deadline_s=int(settings.queue_wait_deadline_s),
            spool_max_bytes=int(settings.spool_max_bytes),
            disk_reserve_bytes=int(settings.disk_reserve_bytes),
        )


def default_limits() -> LimitConfig:
    """The effective :class:`LimitConfig` for this deployment.

    Reads :mod:`ttml_fixer.config` lazily so this module's own imports stay
    stdlib-only (the admin path must be able to import it without a model
    stack).
    """
    from ttml_fixer import config  # lazy: stdlib-only, but keep import cheap

    return LimitConfig.from_settings(config.settings())


def default_body_limit(settings: Any) -> int:
    """Raw request-body byte cap for the given resolved settings.

    Plain alias used by the ASGI body-limit middleware: the cap is the
    configured upload limit plus :data:`MULTIPART_OVERHEAD_BYTES`.
    """
    return LimitConfig.from_settings(settings).max_body_bytes


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def _reject_control_chars(value: str, *, multiline: bool) -> None:
    """Reject control characters/surrogates (a fixed safe message)."""
    allowed = "\t\n\r" if multiline else ""
    for ch in value:
        category = unicodedata.category(ch)
        if (
            category in ("Cs", "Zl", "Zp")
            or (category == "Cc" and ch not in allowed)
        ):
            raise MalformedRequestError(
                "The request contains control characters that are not allowed."
            )


def _normalize_text(
    value: Any,
    *,
    field: str,
    max_chars: int,
    multiline: bool = False,
    required: bool = False,
) -> str:
    """Validate one text field and return its NFC-normalized value."""
    if value is None:
        if required:
            raise MalformedRequestError(f"{field} is required.")
        return ""
    if not isinstance(value, str):
        raise MalformedRequestError(f"{field} must be text.")
    _reject_control_chars(value, multiline=multiline)
    normalized = unicodedata.normalize("NFC", value)
    if required and not normalized.strip():
        raise MalformedRequestError(f"{field} must not be empty.")
    if len(normalized) > max_chars:
        raise PayloadTooLargeError(f"{field} exceeds the maximum allowed length.")
    return normalized


def _normalize_bounded_string(value: Any, *, max_chars: int) -> str:
    """Validate one untrusted context string (never echoed back)."""
    if not isinstance(value, str):
        raise MalformedRequestError(
            "The track context contains a value that is not text."
        )
    _reject_control_chars(value, multiline=False)
    normalized = unicodedata.normalize("NFC", value)
    if len(normalized) > max_chars:
        raise PayloadTooLargeError(
            "The track context exceeds the maximum allowed length."
        )
    return normalized


# ---------------------------------------------------------------------------
# Search request / track context
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizedSearchRequest:
    """Validated, NFC-normalized search input."""

    query: str
    context: dict[str, Any] | None


def _normalize_context(context: Any, limits: LimitConfig) -> dict[str, Any]:
    dump = getattr(context, "model_dump", None)
    if callable(dump):
        try:
            context = dump(mode="json", by_alias=True, exclude_none=True)
        except TypeError:  # duck-typed object without pydantic kwargs
            context = dump()
    if not isinstance(context, Mapping):
        raise MalformedRequestError("The track context must be an object.")
    out: dict[str, Any] = {}
    for key, value in context.items():
        if not isinstance(key, str) or not key:
            raise MalformedRequestError("The track context keys must be text.")
        out[key] = _normalize_context_value(value, limits, depth=1)
    return out


def _normalize_context_value(
    value: Any, limits: LimitConfig, *, depth: int = 1
) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UnprocessableRequestError(
                "The track context numbers must be finite."
            )
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise MalformedRequestError(
            "The track context contains an unsupported value type."
        )
    if isinstance(value, str):
        return _normalize_bounded_string(
            value, max_chars=limits.max_context_field_chars
        )
    if depth > 2:
        raise MalformedRequestError("The track context is nested too deeply.")
    if isinstance(value, Sequence):
        if len(value) > limits.max_context_list_items:
            raise PayloadTooLargeError(
                "The track context exceeds the maximum allowed length."
            )
        # Lists of lists never appear in track context (``sourceLines`` is a
        # list of *objects*); bound the nesting explicitly.
        if any(
            isinstance(item, Sequence) and not isinstance(item, str)
            for item in value
        ):
            raise MalformedRequestError("The track context is nested too deeply.")
        return [
            _normalize_context_value(item, limits, depth=depth + 1)
            for item in value
        ]
    if isinstance(value, Mapping):
        if len(value) > limits.max_context_list_items:
            raise PayloadTooLargeError(
                "The track context exceeds the maximum allowed length."
            )
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise MalformedRequestError(
                    "The track context keys must be text."
                )
            out[key] = _normalize_context_value(item, limits, depth=depth + 1)
        return out
    raise MalformedRequestError(
        "The track context contains an unsupported value type."
    )


def validate_search_request(
    query: str,
    context: Any | None = None,
    *,
    limits: LimitConfig | None = None,
) -> NormalizedSearchRequest:
    """Validate one search request and return its normalized form.

    Raises :class:`ValidationError` subclasses on invalid input; the
    returned query/context are NFC-normalized and bounded.
    """
    limits = limits if limits is not None else default_limits()
    normalized_query = _normalize_text(
        query,
        field="query",
        max_chars=limits.max_query_chars,
        multiline=False,
        required=True,
    )
    normalized_context = (
        None if context is None else _normalize_context(context, limits)
    )
    return NormalizedSearchRequest(query=normalized_query, context=normalized_context)


# ---------------------------------------------------------------------------
# Sentence windows
# ---------------------------------------------------------------------------


def _window_bound(item: Mapping[str, Any], key: str) -> float:
    value = item[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MalformedRequestError(
            "Each sentence must have numeric start_ms and end_ms."
        )
    bound = float(value)
    if not math.isfinite(bound):
        raise UnprocessableRequestError(
            "Sentence window bounds must be finite numbers."
        )
    return bound


def validate_sentence_windows(
    windows: Sequence[Mapping[str, Any]],
    *,
    limits: LimitConfig | None = None,
) -> None:
    """Validate finite, ordered, bounded sentence windows (raise-only).

    Each window must be an object with ``text`` (text), ``start_ms`` and
    ``end_ms`` (finite numbers) satisfying ``0 <= start_ms <= end_ms``; the
    sequence must be ordered by start time.  The count and the total audio
    duration are bounded by :class:`LimitConfig`.
    """
    limits = limits if limits is not None else default_limits()
    if isinstance(windows, (str, bytes)) or not isinstance(windows, Sequence):
        raise MalformedRequestError("sentences must be a JSON array.")
    if len(windows) > limits.max_sentence_windows:
        raise PayloadTooLargeError("Too many sentence windows.")
    if not windows:
        return
    previous_start: float | None = None
    max_end = 0.0
    total_duration_ms = 0.0
    for item in windows:
        if not isinstance(item, Mapping):
            raise MalformedRequestError("Each sentence must be an object.")
        if not all(key in item for key in ("text", "start_ms", "end_ms")):
            raise MalformedRequestError(
                "Each sentence must have text, start_ms, end_ms"
            )
        _normalize_text(
            item["text"],
            field="sentence text",
            max_chars=limits.max_sentence_chars,
            multiline=False,
        )
        start_ms = _window_bound(item, "start_ms")
        end_ms = _window_bound(item, "end_ms")
        if start_ms < 0 or end_ms < start_ms:
            raise UnprocessableRequestError(
                "Sentence window bounds must satisfy 0 <= start_ms <= end_ms."
            )
        if previous_start is not None and start_ms < previous_start:
            raise UnprocessableRequestError(
                "Sentence windows must be ordered by start time."
            )
        previous_start = start_ms
        max_end = max(max_end, end_ms)
        total_duration_ms += end_ms - start_ms
    # ``max_window_span_ms`` bounds the total audio duration a request may
    # reference: every window must end inside it (windows are measured from
    # the start of the audio) and the summed durations must fit too.
    if max_end > limits.max_window_span_ms:
        raise PayloadTooLargeError(
            "The sentence windows extend beyond the allowed audio duration."
        )
    if total_duration_ms > limits.max_window_span_ms:
        raise PayloadTooLargeError(
            "The sentence windows cover more audio than the allowed limit."
        )


# ---------------------------------------------------------------------------
# Lyrics / tokens
# ---------------------------------------------------------------------------


def validate_lyrics(
    text_or_tokens: str | Sequence[str],
    *,
    limits: LimitConfig | None = None,
) -> None:
    """Validate lyrics text or an explicit token list (raise-only).

    Bounds the character count, token count and line count; accepts either
    a (possibly multi-line) string or a sequence of string tokens.
    """
    limits = limits if limits is not None else default_limits()
    if isinstance(text_or_tokens, str):
        text = _normalize_text(
            text_or_tokens,
            field="lyrics",
            max_chars=limits.max_lyrics_chars,
            multiline=True,
        )
        token_count = len(text.split())
        line_count = text.count("\n") + 1
        if token_count > limits.max_lyric_tokens:
            raise PayloadTooLargeError("The lyrics contain too many tokens.")
        if line_count > limits.max_lyric_lines:
            raise PayloadTooLargeError("The lyrics contain too many lines.")
        return
    if isinstance(text_or_tokens, (bytes, bytearray)) or not isinstance(
        text_or_tokens, Sequence
    ):
        raise MalformedRequestError("lyrics must be text or a list of tokens.")
    if len(text_or_tokens) > limits.max_lyric_tokens:
        raise PayloadTooLargeError("The lyrics contain too many tokens.")
    total_chars = 0
    for token in text_or_tokens:
        normalized = _normalize_text(
            token,
            field="lyric token",
            max_chars=limits.max_sentence_chars,
            multiline=False,
        )
        total_chars += len(normalized)
    if total_chars > limits.max_lyrics_chars:
        raise PayloadTooLargeError("The lyrics exceed the maximum allowed length.")


# ---------------------------------------------------------------------------
# Uploads: magic-byte container sniffing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UploadMeta:
    """Validated upload metadata (container decided by magic bytes)."""

    container: str
    media_type: str
    extension: str
    size_bytes: int
    filename: str | None
    declared_mime: str | None
    #: Decoded-duration hint in seconds when cheaply determinable (WAV).
    duration_s: float | None


#: ``ftyp`` brands accepted as audio MP4/M4A.
_M4A_BRANDS = frozenset(
    {b"M4A ", b"M4B ", b"mp42", b"mp41", b"isom", b"iso2", b"3gp4"}
)

#: (signature prefix, bytes to inspect) handled by :func:`_sniff_container`.
_ASF_MAGIC = bytes.fromhex("3026b2758e66cf11")


def _sniff_container(data: bytes) -> tuple[str, str, str] | None:
    """Identify a supported audio container from its magic bytes.

    Returns ``(container, media_type, extension)`` or ``None``.  The
    declared MIME type is never trusted here: a container is accepted only
    when its actual bytes match a supported signature.
    """
    if len(data) >= 12 and data[0:4] == b"RIFF" and data[8:12] == b"WAVE":
        return ("wav", "audio/wav", ".wav")
    if data[0:3] == b"ID3":
        return ("mp3", "audio/mpeg", ".mp3")
    if len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xF6) == 0xF0:
        # ADTS AAC frame sync (layer bits 00) — checked before MP3 because
        # both share the 0xFF sync byte.
        return ("aac", "audio/aac", ".aac")
    if len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
        return ("mp3", "audio/mpeg", ".mp3")
    if data[0:4] == b"fLaC":
        return ("flac", "audio/flac", ".flac")
    if data[0:4] == b"OggS":
        return ("ogg", "audio/ogg", ".ogg")
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in _M4A_BRANDS:
        return ("mp4", "audio/mp4", ".m4a")
    if len(data) >= 12 and data[0:4] == b"FORM" and data[8:12] in (
        b"AIFF",
        b"AIFC",
    ):
        return ("aiff", "audio/aiff", ".aiff")
    if data[0:4] == b".snd":
        return ("au", "audio/basic", ".au")
    if data[0:8] == _ASF_MAGIC:
        return ("wma", "audio/x-ms-wma", ".wma")
    return None


def _wav_duration_s(data: bytes) -> float | None:
    """Best-effort decoded duration (seconds) from a WAV header.

    Returns ``None`` for anything that is not a cleanly parseable RIFF/WAVE
    header; parsing failures are never rejections on their own.
    """
    if len(data) < 12 or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    pos = 12
    byte_rate: int | None = None
    data_size: int | None = None
    for _ in range(64):  # bounded walk; malformed sizes just stop parsing
        if pos + 8 > len(data):
            break
        chunk_id = data[pos : pos + 4]
        chunk_size = int.from_bytes(data[pos + 4 : pos + 8], "little")
        body = pos + 8
        if chunk_id == b"fmt " and chunk_size >= 16 and body + 16 <= len(data):
            _format, _channels, _rate, byte_rate, _align, _bits = (
                struct.unpack_from("<HHIIHH", data, body)
            )
        elif chunk_id == b"data":
            data_size = min(chunk_size, max(0, len(data) - body))
        if byte_rate is not None and data_size is not None:
            break
        if chunk_size <= 0:
            break
        pos = body + chunk_size + (chunk_size % 2)
    if not byte_rate or data_size is None:
        return None
    return data_size / float(byte_rate)


def validate_upload(
    filename: str | None,
    declared_mime: str | None,
    data: bytes,
    *,
    limits: LimitConfig | None = None,
) -> UploadMeta:
    """Validate one uploaded recording and return its sniffed metadata.

    Raise-only on error.  Container validity comes from magic-byte sniffing
    of the actual payload (never just the declared MIME type); the declared
    type is recorded but advisory.  Empty and oversized payloads are
    rejected here too (defence in depth behind the streaming body cap).
    """
    limits = limits if limits is not None else default_limits()
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise MalformedRequestError("The upload must be a byte payload.")
    payload = bytes(data)
    if not payload:
        raise MalformedRequestError("The uploaded file is empty.")
    if len(payload) > limits.max_upload_bytes:
        raise PayloadTooLargeError("The upload exceeds the maximum allowed size.")

    clean_name: str | None = None
    if filename is not None:
        clean_name = _normalize_text(
            filename,
            field="filename",
            max_chars=limits.max_filename_chars,
            multiline=False,
        ).strip()
        clean_name = clean_name.replace("\\", "/").rsplit("/", 1)[-1] or None

    clean_mime: str | None = None
    if declared_mime is not None:
        clean_mime = _normalize_text(
            declared_mime,
            field="content type",
            max_chars=limits.max_content_type_chars,
            multiline=False,
        ).strip() or None

    sniffed = _sniff_container(payload)
    if sniffed is None:
        raise UnsupportedMediaTypeError()
    container, media_type, extension = sniffed

    duration_s = _wav_duration_s(payload) if container == "wav" else None
    if duration_s is not None and duration_s > limits.max_decoded_seconds:
        raise PayloadTooLargeError(
            "The decoded audio duration exceeds the configured limit."
        )

    return UploadMeta(
        container=container,
        media_type=media_type,
        extension=extension,
        size_bytes=len(payload),
        filename=clean_name,
        declared_mime=clean_mime,
        duration_s=duration_s,
    )


# ---------------------------------------------------------------------------
# Raw request-body byte limits
# ---------------------------------------------------------------------------


class RequestBodyByteCounter:
    """Streaming raw-body byte cap for multipart spool-abuse defense.

    Members:

    * ``limit: int`` — the configured cap in bytes.
    * ``checked: int`` — cumulative bytes fed so far.
    * ``feed(chunk: bytes) -> int`` — accumulate ``chunk`` and return the
      new total; raises :class:`PayloadTooLargeError` as soon as the
      cumulative size exceeds ``limit``, before the full body is buffered.
    * ``remaining: int`` — ``max(limit - checked, 0)``.

    The caller adapts transport-level messages (for example ASGI
    ``http.request`` chunks) and raises/propagates
    :class:`PayloadTooLargeError` on overflow.
    """

    def __init__(self, limit: int) -> None:
        self.limit = int(limit)
        self.checked = 0

    @property
    def remaining(self) -> int:
        return max(self.limit - self.checked, 0)

    def feed(self, chunk: bytes) -> int:
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError("chunk must be a bytes-like payload")
        self.checked += len(chunk)
        if self.checked > self.limit:
            raise PayloadTooLargeError()
        return self.checked


def check_content_length(declared: str | int | None, limit: int) -> int | None:
    """Validate a raw ``Content-Length`` value against ``limit``.

    Returns the declared integer size, or ``None`` when no length was
    declared (chunked/absent).  Raises :class:`MalformedRequestError` for
    garbage or negative values and :class:`PayloadTooLargeError` when the
    declared size exceeds ``limit`` (reject before reading any body byte).
    """
    if declared is None:
        return None
    if isinstance(declared, bool):
        raise MalformedRequestError("Invalid Content-Length header.")
    if isinstance(declared, int):
        size = declared
    elif isinstance(declared, str):
        text = declared.strip()
        if not text:
            return None  # blank header value: treat as absent (chunked)
        if not text.isdigit():
            raise MalformedRequestError("Invalid Content-Length header.")
        size = int(text)
    else:
        raise MalformedRequestError("Invalid Content-Length header.")
    if size > int(limit):
        raise PayloadTooLargeError()
    return size
