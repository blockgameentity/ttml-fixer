"""Unit battery for ``ttml_fixer.services.validation`` (roadmap R3.2).

Covers every public entry point of the validation layer with deterministic
inputs only: title/context text rules (lengths, control characters, NFC
normalization), finite ordered sentence windows (NaN/inf, ordering, count
and duration bounds), lyrics/token limits, magic-byte container sniffing,
raw request-body byte limits, and the typed client-safe error contract.

The whole module runs under the offline guard: ``services.validation`` is
stdlib-first and torch-free (it must be importable in the admin path later),
which ``test_stdlib_only_import_under_guard`` proves by loading the module
source with the model-stack import blocker armed.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import FrozenInstanceError

import pytest

from test_support.loader import load_service
from ttml_fixer import config
from ttml_fixer.services import validation
from ttml_fixer.services.validation import (
    LimitConfig,
    MalformedRequestError,
    PayloadTooLargeError,
    RequestBodyByteCounter,
    UnprocessableRequestError,
    UnsupportedMediaTypeError,
    ValidationError,
    check_content_length,
    default_limits,
    validate_lyrics,
    validate_search_request,
    validate_sentence_windows,
    validate_upload,
)


# Minimal RIFF/WAVE header with 0.5 s of 16 kHz mono PCM (deterministic).
def _wav_bytes(duration_s: float = 0.5, sample_rate: int = 16000) -> bytes:
    import struct

    n_frames = int(duration_s * sample_rate)
    data_size = n_frames * 2
    fmt = struct.pack("<HHIIHH", 1, 1, sample_rate, sample_rate * 2, 2, 16)
    body = (
        b"WAVE"
        + b"fmt "
        + (16).to_bytes(4, "little")
        + fmt
        + b"data"
        + data_size.to_bytes(4, "little")
        + b"\x00" * data_size
    )
    return b"RIFF" + (4 + len(body) - 8).to_bytes(4, "little") + body


def _window(start_ms: float, end_ms: float, text: str = "hello") -> dict:
    return {"text": text, "start_ms": start_ms, "end_ms": end_ms}


# ---------------------------------------------------------------------------
# Error contract
# ---------------------------------------------------------------------------


def test_error_hierarchy_and_public_shape(offline):
    errors = [
        MalformedRequestError(),
        PayloadTooLargeError(),
        UnsupportedMediaTypeError(),
        UnprocessableRequestError(),
    ]
    expected = [
        (400, "malformed_request"),
        (413, "payload_too_large"),
        (415, "unsupported_media_type"),
        (422, "unprocessable_request"),
    ]
    for exc, (status, code) in zip(errors, expected, strict=True):
        assert isinstance(exc, ValidationError)
        assert exc.http_status == status
        assert exc.code == code
        body = exc.as_response()
        assert set(body) == {"detail", "code", "retry_after_s"}
        assert body["code"] == code
        assert body["detail"] == exc.public_message
        assert body["retry_after_s"] is None
        assert exc.retry_after_s is None


def test_error_messages_leak_no_input_or_paths(tmp_path, offline):
    """Public messages are fixed strings: no paths, secrets, or raw input."""
    secret = "SUPERSECRET_" + str(tmp_path)
    offenders = []
    invalid_calls = [
        lambda: validate_search_request(secret + "\x00x"),
        lambda: validate_upload(secret + ".wav", "audio/wav", secret.encode()),
        lambda: validate_lyrics(secret * 10_000),
        lambda: validate_sentence_windows([_window(5, 1, secret)]),
        lambda: validate_sentence_windows([{"text": secret}]),
    ]
    for call in invalid_calls:
        try:
            call()
        except ValidationError as exc:
            offenders.append(str(exc))
    assert len(offenders) == len(invalid_calls)
    for message in offenders:
        assert "SUPERSECRET" not in message
        assert str(tmp_path) not in message
        assert "\\" not in message
        assert "/" not in message
        assert ".py" not in message


def test_stdlib_only_import_under_guard(offline):
    """The module body loads with the model-stack import blocker armed."""
    module = load_service("validation")
    assert callable(module.default_limits)
    assert issubclass(module.PayloadTooLargeError, module.ValidationError)


# ---------------------------------------------------------------------------
# LimitConfig / default_limits
# ---------------------------------------------------------------------------


def test_default_limits_mirror_resolved_config(offline):
    limits = default_limits()
    settings = config.settings()
    assert limits.max_upload_bytes == settings.max_upload_bytes
    assert limits.max_decoded_seconds == settings.max_decoded_seconds
    assert limits.max_queued_work == settings.max_queued_work
    assert limits.max_active_per_principal == settings.max_active_per_principal
    assert limits.max_subscribers == settings.max_subscribers
    assert limits.queue_wait_deadline_s == settings.queue_wait_deadline_s
    assert limits.spool_max_bytes == settings.spool_max_bytes
    assert limits.disk_reserve_bytes == settings.disk_reserve_bytes
    assert limits.max_request_body_bytes == (
        limits.max_upload_bytes + validation.MULTIPART_OVERHEAD_BYTES
    )


def test_limit_config_from_settings_reads_env_overrides(offline):
    settings = config.resolve_settings(
        {
            "TTML_FIXER_MAX_SUBSCRIBERS": "42",
            "TTML_FIXER_MAX_UPLOAD_BYTES": "2097152",
            "TTML_FIXER_MAX_ACTIVE_PER_PRINCIPAL": "7",
        }
    )
    limits = LimitConfig.from_settings(settings)
    assert limits.max_subscribers == 42
    assert limits.max_upload_bytes == 2 * 1024 * 1024
    assert limits.max_active_per_principal == 7
    assert limits.max_request_body_bytes == 2 * 1024 * 1024 + (
        validation.MULTIPART_OVERHEAD_BYTES
    )


def test_limit_config_is_frozen_and_derives_body_cap(offline):
    limits = LimitConfig(max_upload_bytes=100)
    assert limits.max_request_body_bytes == 100 + validation.MULTIPART_OVERHEAD_BYTES
    assert limits.max_body_bytes == limits.max_request_body_bytes
    with pytest.raises(FrozenInstanceError):
        limits.max_upload_bytes = 5  # type: ignore[misc]


def test_default_body_limit_alias(offline):
    settings = config.resolve_settings({"TTML_FIXER_MAX_UPLOAD_BYTES": "2097152"})
    assert validation.default_body_limit(settings) == (
        2 * 1024 * 1024 + validation.MULTIPART_OVERHEAD_BYTES
    )
    assert validation.default_body_limit(settings) == LimitConfig.from_settings(
        settings
    ).max_body_bytes


# ---------------------------------------------------------------------------
# Search request / title / context
# ---------------------------------------------------------------------------


def test_search_request_normalizes_to_nfc(offline):
    decomposed = "Cafe\u0301"  # "Café" as e + combining acute
    result = validate_search_request(decomposed)
    assert result.query == unicodedata.normalize("NFC", decomposed)
    assert result.query == "Caf\u00e9"
    assert result.context is None


def test_search_request_requires_nonempty_query(offline):
    with pytest.raises(MalformedRequestError):
        validate_search_request("")
    with pytest.raises(MalformedRequestError):
        validate_search_request("   ")
    with pytest.raises(MalformedRequestError):
        validate_search_request(None)  # type: ignore[arg-type]


def test_search_request_rejects_control_chars(offline):
    for bad in ("q\x00x", "q\x1bx", "q\u2028x"):
        with pytest.raises(MalformedRequestError):
            validate_search_request(bad)


def test_search_request_overlong_query_is_413(offline):
    limits = LimitConfig(max_query_chars=10)
    with pytest.raises(PayloadTooLargeError) as exc:
        validate_search_request("x" * 11, limits=limits)
    assert exc.value.http_status == 413


def test_search_request_non_string_query_is_400(offline):
    with pytest.raises(MalformedRequestError):
        validate_search_request(123)  # type: ignore[arg-type]


def test_search_context_normalization(offline):
    context = {
        "title": "Cafe\u0301",
        "artists": ["A", "B"],
        "duration_ms": 180000,
        "explicit": None,
        "isrc": "USUM70400123",
    }
    result = validate_search_request("song", context)
    assert result.context is not None
    assert result.context["title"] == "Caf\u00e9"
    assert result.context["artists"] == ["A", "B"]
    assert result.context["duration_ms"] == 180000
    assert result.context["explicit"] is None


def test_search_context_accepts_duck_typed_model(offline):
    class FakeModel:
        def model_dump(self, **_kwargs):
            return {"title": "T", "artists": ["X"]}

    result = validate_search_request("song", FakeModel())
    assert result.context == {"title": "T", "artists": ["X"]}


def test_search_context_rejects_non_finite_numbers(offline):
    with pytest.raises(UnprocessableRequestError):
        validate_search_request("song", {"duration_ms": math.nan})
    with pytest.raises(UnprocessableRequestError):
        validate_search_request("song", {"duration_ms": math.inf})


def test_search_context_rejects_bad_types_and_shapes(offline):
    for bad in (42, "text", ["list"], b"bytes"):
        with pytest.raises(MalformedRequestError):
            validate_search_request("song", bad)  # type: ignore[arg-type]
    with pytest.raises(MalformedRequestError):
        validate_search_request("song", {"nested": [[1, 2], [3]]})


def test_search_context_bounds(offline):
    limits = LimitConfig(max_context_field_chars=3, max_context_list_items=2)
    with pytest.raises(PayloadTooLargeError):
        validate_search_request("q", {"title": "abcd"}, limits=limits)
    with pytest.raises(PayloadTooLargeError):
        validate_search_request("q", {"artists": ["a", "b", "c"]}, limits=limits)


# ---------------------------------------------------------------------------
# Sentence windows
# ---------------------------------------------------------------------------


def test_sentence_windows_accept_valid(offline):
    validate_sentence_windows(
        [_window(0, 1000), _window(1000, 2500, "world")]
    )
    validate_sentence_windows([])


def test_sentence_windows_reject_non_array(offline):
    for bad in ('{"a": 1}', "text", 42, None):
        with pytest.raises(MalformedRequestError):
            validate_sentence_windows(bad)  # type: ignore[arg-type]


def test_sentence_windows_reject_malformed_items(offline):
    with pytest.raises(MalformedRequestError):
        validate_sentence_windows(["not a sentence"])  # type: ignore[arg-type]
    with pytest.raises(MalformedRequestError):
        validate_sentence_windows([{"text": "x", "start_ms": 0}])
    with pytest.raises(MalformedRequestError):
        validate_sentence_windows([_window("0", 100)])  # type: ignore[arg-type]
    with pytest.raises(MalformedRequestError):
        validate_sentence_windows([_window(True, 100)])


def test_sentence_windows_reject_non_finite_bounds(offline):
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(UnprocessableRequestError):
            validate_sentence_windows([_window(bad, 100)])
        with pytest.raises(UnprocessableRequestError):
            validate_sentence_windows([_window(0, bad)])


def test_sentence_windows_reject_invalid_spans(offline):
    with pytest.raises(UnprocessableRequestError):
        validate_sentence_windows([_window(1000, 500)])  # end before start
    with pytest.raises(UnprocessableRequestError):
        validate_sentence_windows([_window(-1, 500)])  # negative start


def test_sentence_windows_reject_unordered(offline):
    with pytest.raises(UnprocessableRequestError):
        validate_sentence_windows(
            [_window(1000, 2000), _window(500, 900)]
        )


def test_sentence_windows_count_bound_is_413(offline):
    limits = LimitConfig(max_sentence_windows=2)
    with pytest.raises(PayloadTooLargeError):
        validate_sentence_windows(
            [_window(0, 1), _window(1, 2), _window(2, 3)], limits=limits
        )


def test_sentence_windows_total_duration_bound_is_413(offline):
    limits = LimitConfig(max_window_span_ms=1000.0)
    with pytest.raises(PayloadTooLargeError):
        validate_sentence_windows([_window(0, 600), _window(600, 1200)], limits=limits)
    # The absolute span is bounded even when summed durations are small.
    with pytest.raises(PayloadTooLargeError):
        validate_sentence_windows([_window(5000, 5100)], limits=limits)


def test_sentence_windows_text_rules(offline):
    with pytest.raises(MalformedRequestError):
        validate_sentence_windows([_window(0, 1, text=123)])  # type: ignore[arg-type]
    with pytest.raises(MalformedRequestError):
        validate_sentence_windows([_window(0, 1, text="a\x00b")])
    limits = LimitConfig(max_sentence_chars=2)
    with pytest.raises(PayloadTooLargeError):
        validate_sentence_windows([_window(0, 1, "abcd")], limits=limits)


# ---------------------------------------------------------------------------
# Lyrics / tokens
# ---------------------------------------------------------------------------


def test_lyrics_string_ok(offline):
    validate_lyrics("hello world\nsecond line")
    validate_lyrics("")


def test_lyrics_limits_are_413(offline):
    with pytest.raises(PayloadTooLargeError):
        validate_lyrics("x" * 200_000)
    with pytest.raises(PayloadTooLargeError):
        validate_lyrics("word " * 40_000)
    with pytest.raises(PayloadTooLargeError):
        validate_lyrics("\n" * 20_000)


def test_lyrics_control_chars(offline):
    with pytest.raises(MalformedRequestError):
        validate_lyrics("bad\x00lyric")
    validate_lyrics("tabs\tand\nnewlines\r\nare fine")


def test_lyrics_token_list(offline):
    validate_lyrics(["hello", "world"])
    with pytest.raises(MalformedRequestError):
        validate_lyrics(["ok", 123])  # type: ignore[list-item]
    with pytest.raises(MalformedRequestError):
        validate_lyrics(b"bytes")  # type: ignore[arg-type]
    limits = LimitConfig(max_lyric_tokens=2)
    with pytest.raises(PayloadTooLargeError):
        validate_lyrics(["a", "b", "c"], limits=limits)
    limits = LimitConfig(max_lyrics_chars=3)
    with pytest.raises(PayloadTooLargeError):
        validate_lyrics(["abc", "de"], limits=limits)


def test_lyrics_custom_limits_are_configurable(offline):
    limits = LimitConfig(max_lyric_tokens=3, max_lyrics_chars=100)
    validate_lyrics("one two three", limits=limits)
    with pytest.raises(PayloadTooLargeError):
        validate_lyrics("one two three four", limits=limits)


# ---------------------------------------------------------------------------
# Uploads: magic-byte sniffing
# ---------------------------------------------------------------------------


def test_sniff_supported_containers(offline):
    cases = [
        (_wav_bytes(), "wav", "audio/wav", ".wav"),
        (b"ID3" + b"\x00" * 32, "mp3", "audio/mpeg", ".mp3"),
        (b"\xff\xfb\x90\x00" + b"\x00" * 32, "mp3", "audio/mpeg", ".mp3"),
        (b"\xff\xf1\x50\x80" + b"\x00" * 32, "aac", "audio/aac", ".aac"),
        (b"fLaC" + b"\x00" * 32, "flac", "audio/flac", ".flac"),
        (b"OggS" + b"\x00" * 32, "ogg", "audio/ogg", ".ogg"),
        (b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 32, "mp4", "audio/mp4", ".m4a"),
        (b"FORM" + (32).to_bytes(4, "big") + b"AIFF" + b"\x00" * 32,
         "aiff", "audio/aiff", ".aiff"),
        (b".snd" + b"\x00" * 32, "au", "audio/basic", ".au"),
        (bytes.fromhex("3026b2758e66cf11") + b"\x00" * 32,
         "wma", "audio/x-ms-wma", ".wma"),
    ]
    for data, container, media_type, extension in cases:
        meta = validate_upload("x.bin", "application/octet-stream", data)
        assert meta.container == container, data[:8]
        assert meta.media_type == media_type
        assert meta.extension == extension
        assert meta.size_bytes == len(data)


def test_sniffing_ignores_declared_mime(offline):
    """Container validity comes from the bytes, not the declared type."""
    wav = _wav_bytes()
    meta = validate_upload("weird.mp3", "audio/mpeg", wav)
    assert meta.container == "wav"  # bytes win over both name and MIME
    meta = validate_upload("weird.bin", "application/octet-stream", wav)
    assert meta.container == "wav"


def test_garbage_upload_is_415(offline):
    for data in (b"garbage", b"", b"\x00" * 4096, b"<html>not audio</html>"):
        if not data:
            continue
        with pytest.raises(UnsupportedMediaTypeError) as exc:
            validate_upload("song.wav", "audio/wav", data)
        assert exc.value.http_status == 415
    with pytest.raises(UnsupportedMediaTypeError):
        validate_upload(None, None, b"garbage")


def test_empty_upload_is_400(offline):
    with pytest.raises(MalformedRequestError):
        validate_upload("song.wav", "audio/wav", b"")


def test_oversize_upload_is_413(offline):
    limits = LimitConfig(max_upload_bytes=16)
    with pytest.raises(PayloadTooLargeError) as exc:
        validate_upload("song.wav", "audio/wav", _wav_bytes(), limits=limits)
    assert exc.value.http_status == 413


def test_non_bytes_upload_is_400(offline):
    with pytest.raises(MalformedRequestError):
        validate_upload("song.wav", "audio/wav", "not bytes")  # type: ignore[arg-type]


def test_wav_duration_hint_and_decoded_cap(offline):
    meta = validate_upload("song.wav", "audio/wav", _wav_bytes(0.5))
    assert meta.duration_s == pytest.approx(0.5)
    limits = LimitConfig(max_decoded_seconds=0.25)
    with pytest.raises(PayloadTooLargeError):
        validate_upload("song.wav", "audio/wav", _wav_bytes(0.5), limits=limits)


def test_filename_and_declared_mime_rules(offline):
    wav = _wav_bytes()
    meta = validate_upload(None, None, wav)
    assert meta.filename is None
    assert meta.declared_mime is None
    meta = validate_upload("  song.wav  ", " audio/wav ", wav)
    assert meta.filename == "song.wav"
    assert meta.declared_mime == "audio/wav"
    # Path components are stripped from the recorded name.
    meta = validate_upload("dir\\sub\\song.wav", None, wav)
    assert meta.filename == "song.wav"
    with pytest.raises(MalformedRequestError):
        validate_upload("bad\x00name.wav", None, wav)
    with pytest.raises(MalformedRequestError):
        validate_upload("song.wav", "audio\x00/wav", wav)
    limits = LimitConfig(max_filename_chars=4)
    with pytest.raises(PayloadTooLargeError):
        validate_upload("toolong.wav", None, wav, limits=limits)


# ---------------------------------------------------------------------------
# Raw request-body byte limits
# ---------------------------------------------------------------------------


def test_check_content_length(offline):
    assert check_content_length(None, 100) is None
    assert check_content_length("", 100) is None
    assert check_content_length("42", 100) == 42
    assert check_content_length(42, 100) == 42
    assert check_content_length(" 42 ", 100) == 42
    assert check_content_length(100, 100) == 100
    with pytest.raises(PayloadTooLargeError) as exc:
        check_content_length(101, 100)
    assert exc.value.http_status == 413
    for bad in ("abc", "-1", "4.2", "1e3", True, b"12", "12\x00"):
        with pytest.raises(MalformedRequestError):
            check_content_length(bad, 100)  # type: ignore[arg-type]


def test_request_body_byte_counter(offline):
    counter = RequestBodyByteCounter(10)
    assert counter.limit == 10
    assert counter.checked == 0
    assert counter.remaining == 10
    assert counter.feed(b"12345") == 5
    assert counter.checked == 5
    assert counter.remaining == 5
    assert counter.feed(b"12345") == 10
    with pytest.raises(PayloadTooLargeError) as exc:
        counter.feed(b"x")
    assert exc.value.http_status == 413
    assert counter.checked == 11
    with pytest.raises(TypeError):
        counter.feed("not bytes")  # type: ignore[arg-type]
