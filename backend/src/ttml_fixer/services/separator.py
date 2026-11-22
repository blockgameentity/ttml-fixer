"""Vocal separation, so the aligner hears the singer instead of the band.

A forced aligner is a speech model. Everything that is not the voice, drums,
bass, guitars, synths, is interference, and the benchmark shows exactly what it
costs: the same words that align to within 200 ms 100% of the time in clean
speech drop to 75% when the band is as loud as the voice. Separating the vocal
stem before alignment removes that interference.

Separation runs with torchaudio's bundled Hybrid Demucs, which needs no extra
dependency, and is applied in overlapping chunks so a full song does not have
to fit in VRAM at once. CUDA inference failures are retried on the CPU; other
failures are propagated so the caller cannot silently align the full mix.
"""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch

from ..constants import (
    DEMUCS_BATCH,
    DEMUCS_FP32,
    DEMUCS_SR,
    ENV_MOCK_MODELS,
    TORCH_COMPILE,
    separate_vocals_enabled,
)
from ..constants import DEMUCS_CHUNK_SECONDS as CHUNK_SECONDS
from ..constants import DEMUCS_OVERLAP_SECONDS as OVERLAP_SECONDS
from ..constants import STEM_HPF_CUTOFF_HZ as HPF_CUTOFF_HZ
from ..constants import STEM_HPF_ENABLED as HPF_ENABLED
from . import gpu_guard, kernels
from .model_runtime import is_cuda_oom, resolve_model_device

logger = logging.getLogger(__name__)


_PRESEPARATED_PROOF = object()


@dataclass(frozen=True, slots=True, init=False)
class PreSeparatedAudio:
    """Explicit per-job contract for a validated, already-separated vocal stem.

    Pass this wrapper through a downstream separation seam to prevent a second
    Demucs pass. Raw tensors are always treated as mixes; no content or shape
    heuristic silently promotes them to pre-separated audio.
    """

    waveform: torch.Tensor
    sample_rate: int
    source_content_hash: str
    separation_config_key: str
    job_id: str

    def __init__(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
        source_content_hash: str,
        separation_config_key: str,
        job_id: str,
        *,
        _proof: object = None,
    ) -> None:
        if _proof is not _PRESEPARATED_PROOF:
            raise TypeError(
                "PreSeparatedAudio values must come from successful separation"
            )
        object.__setattr__(self, "waveform", waveform)
        object.__setattr__(self, "sample_rate", sample_rate)
        object.__setattr__(self, "source_content_hash", source_content_hash)
        object.__setattr__(self, "separation_config_key", separation_config_key)
        object.__setattr__(self, "job_id", job_id)
        self.__post_init__()

    def __post_init__(self) -> None:
        for name, digest in (
            ("source_content_hash", self.source_content_hash),
            ("separation_config_key", self.separation_config_key),
        ):
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest.lower())
            ):
                raise ValueError(f"{name} must be a 64-character SHA-256 hex digest")
        if not isinstance(self.job_id, str) or not self.job_id:
            raise ValueError("pre-separated audio must carry its owning job_id")
        if (
            isinstance(self.sample_rate, bool)
            or not isinstance(self.sample_rate, int)
            or self.sample_rate <= 0
        ):
            raise ValueError("pre-separated audio sample_rate must be positive")
        if not isinstance(self.waveform, torch.Tensor):
            raise TypeError("pre-separated audio waveform must be a torch.Tensor")
        if self.waveform.ndim != 1 or self.waveform.numel() == 0:
            raise ValueError("pre-separated audio must be a non-empty mono waveform")

    def window(self, start_ms: int | float, end_ms: int | float) -> torch.Tensor:
        """Return a bounded view into the vocal stem; do not copy or retain it."""
        start, end = float(start_ms), float(end_ms)
        if not (math.isfinite(start) and math.isfinite(end)) or end < start:
            raise ValueError("audio window must have finite ordered bounds")
        lo = max(0, int(start * self.sample_rate / 1000))
        hi = min(self.waveform.numel(), int(end * self.sample_rate / 1000))
        if hi <= lo:
            raise ValueError("audio window is empty or outside the vocal stem")
        return self.waveform[lo:hi]


def _mock_mode() -> bool:
    """Read mock mode dynamically for long-lived test/server module imports."""
    from ..constants import env_bool

    return env_bool(ENV_MOCK_MODELS, False)


def enabled() -> bool:
    """Whether vocal separation should run.

    On by default: the benchmark shows it is the single largest accuracy win
    for real music. Alignment fails closed if it is disabled or unavailable;
    the original full mix is never returned as an alignment input.
    """
    return separate_vocals_enabled()


def _validate_separation_input(waveform: torch.Tensor, sample_rate: int) -> None:
    """Reject oversized source audio before float conversion/resampling."""
    if not isinstance(waveform, torch.Tensor):
        raise TypeError("vocal separation input must be a torch.Tensor")
    if waveform.ndim != 1 or waveform.numel() == 0:
        raise ValueError("vocal separation requires non-empty mono audio")
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or sample_rate <= 0
        or sample_rate > 192_000
    ):
        raise ValueError("vocal separation sample rate is outside supported bounds")
    from .. import config as config_mod

    max_seconds = int(config_mod.settings().max_decoded_seconds)
    if waveform.numel() / sample_rate > max_seconds:
        raise ValueError(
            f"vocal separation input exceeds the {max_seconds}s decoded-duration limit"
        )
    source_bytes = waveform.numel() * max(4, waveform.element_size())
    if source_bytes > 512 * 1024 * 1024:
        raise ValueError("vocal separation input exceeds the expanded-sample limit")


def _waveform_content_hash(waveform: torch.Tensor) -> str:
    """Hash a validated mono tensor in bounded chunks, without a full copy."""
    digest = hashlib.sha256()
    digest.update(f"{waveform.dtype}:{waveform.numel()}".encode("ascii"))
    step = 1 << 20
    for start in range(0, waveform.numel(), step):
        chunk = waveform[start : start + step].detach().cpu().contiguous()
        digest.update(memoryview(chunk.numpy()).cast("B"))
    return digest.hexdigest()


def _separation_cache_config(separator: Any, sample_rate: int) -> dict[str, Any]:
    """Output-affecting separator configuration for a per-job artifact key."""
    explicit = getattr(separator, "cache_identity", None)
    if callable(explicit):
        explicit = explicit()
    return {
        "schema": 1,
        "separator": explicit or f"{type(separator).__module__}.{type(separator).__qualname__}",
        "model": "torchaudio.HDEMUCS_HIGH_MUSDB_PLUS",
        # Runtime device/dtype can change after a CUDA OOM fallback. Use the
        # requested policy so the per-job cache key stays stable across that
        # fallback and does not repeat an already completed separation.
        "requested_device": str(getattr(separator, "requested_device", "unknown")),
        "model_device": str(
            getattr(
                separator,
                "cache_device",
                getattr(separator, "requested_device", "unknown"),
            )
        ),
        "dtype_policy": "fp32" if DEMUCS_FP32 else "model-default",
        "sample_rate": sample_rate,
        "demucs_sample_rate": DEMUCS_SR,
        "chunk_seconds": CHUNK_SECONDS,
        "overlap_seconds": OVERLAP_SECONDS,
        "batch": DEMUCS_BATCH,
        "fp32": DEMUCS_FP32,
        "highpass": HPF_ENABLED,
        "highpass_cutoff_hz": HPF_CUTOFF_HZ,
        "mock_mode": _mock_mode(),
    }


def _build_stereo_view(
    waveform: torch.Tensor,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Make the two-channel Demucs view without duplicating a full source."""
    return waveform.reshape(1, 1, -1).expand(1, 2, -1).to(device, dtype=dtype)


def _same_audio(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Compare same-shaped signals in bounded CPU slices (no full clone)."""
    if left is right:
        return True
    if tuple(left.shape) != tuple(right.shape):
        return False
    if left.ndim != 1:
        left = left.flatten()
        right = right.flatten()
    step = 1 << 20
    for start in range(0, left.numel(), step):
        end = min(left.numel(), start + step)
        if not torch.equal(
            left[start:end].detach().cpu(), right[start:end].detach().cpu()
        ):
            return False
    return True


def _all_finite(waveform: torch.Tensor) -> bool:
    """Check stem validity without allocating a full-waveform boolean mask."""
    step = 1 << 20
    for start in range(0, waveform.numel(), step):
        if not bool(torch.isfinite(waveform[start : start + step]).all().item()):
            return False
    return True


def separate_for_job(
    waveform: torch.Tensor | PreSeparatedAudio,
    sample_rate: int = 16000,
    *,
    job_cache: Any = None,
    source_content_hash: str | None = None,
    separator: Any = None,
) -> PreSeparatedAudio:
    """Separate/cache one full mix or accept an explicit pre-separated stem.

    Passing :class:`PreSeparatedAudio` is the only supported signal that a
    waveform is already separated; such inputs are validated and returned as
    is, never separated again. A raw tensor always requires the separator, and
    failures propagate rather than substituting the original mix.
    """
    if isinstance(waveform, PreSeparatedAudio):
        if waveform.sample_rate != sample_rate:
            raise ValueError("pre-separated audio sample rate mismatch")
        if job_cache is not None and waveform.job_id != job_cache.job_id:
            raise ValueError("pre-separated audio belongs to a different job")
        if source_content_hash and waveform.source_content_hash != source_content_hash:
            raise ValueError("pre-separated audio belongs to different source content")
        return waveform

    _validate_separation_input(waveform, sample_rate)
    if not enabled():
        raise RuntimeError("required vocal separation is disabled")
    instance = separator if separator is not None else get_separator()
    if source_content_hash is None:
        source_content_hash = _waveform_content_hash(waveform)

    from .audio import audio_artifact_cache_key

    cache_config = _separation_cache_config(instance, sample_rate)
    config_key = audio_artifact_cache_key(source_content_hash, cache_config)
    job_id = str(getattr(job_cache, "job_id", "direct-call"))

    def compute() -> PreSeparatedAudio:
        vocals = instance.separate(waveform, sample_rate)
        if (
            not isinstance(vocals, torch.Tensor)
            or vocals.ndim != 1
            or vocals.numel() == 0
        ):
            raise RuntimeError("vocal separator returned an empty or invalid stem")
        if vocals.numel() != waveform.shape[-1]:
            raise RuntimeError(
                "vocal separator returned a stem with a mismatched sample count"
            )
        if not _all_finite(vocals):
            raise RuntimeError("vocal separator returned non-finite samples")
        if _same_audio(vocals, waveform):
            raise RuntimeError("vocal separator returned the original full mix")
        return PreSeparatedAudio(
            waveform=vocals,
            sample_rate=sample_rate,
            source_content_hash=source_content_hash,
            separation_config_key=config_key,
            job_id=job_id,
            _proof=_PRESEPARATED_PROOF,
        )

    if job_cache is None:
        return compute()
    return job_cache.get_or_create(
        "separated_vocals", source_content_hash, cache_config, compute
    )


class VocalSeparator:
    """Extracts the vocal stem from a mixed recording using Hybrid Demucs."""

    def __init__(self, device: str = "cuda"):
        self.requested_device = device
        self.device = resolve_model_device(device)
        # Stable initial device policy for the job cache key. A CUDA OOM may
        # switch ``self.device`` to CPU, but must not cause a second cache miss.
        self.cache_device = self.device
        self.model: Any = None
        self.sources: list[str] | None = None
        self.dtype = torch.float32
        self._loaded = False
        self._compiled = False
        self._force_cpu = False

    def load(self) -> None:
        if self._loaded:
            return
        if _mock_mode():
            self._loaded = True
            return

        from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS as bundle

        from . import model_registry

        logger.info("Loading Hybrid Demucs for vocal separation...")
        # Make sure the weights are on disk before allocating VRAM.
        model_registry.ensure_present("demucs")
        self.device = (
            "cpu" if self._force_cpu else resolve_model_device(self.requested_device)
        )
        gpu_guard.apply()
        # fp16 (T1.2): roughly halves VRAM and doubles throughput, with an
        # escape hatch for mixes where fp16 Demucs emits artifacts.
        self.dtype = (
            torch.float32
            if self.device != "cuda" or DEMUCS_FP32
            else torch.float16
        )
        try:
            model = bundle.get_model().to(self.device).eval()
        except Exception as exc:
            if self.device != "cuda" or not is_cuda_oom(exc):
                raise
            logger.warning(
                "Vocal separator CUDA allocation failed; retrying from system RAM: %s",
                exc,
            )
            self._force_cpu = True
            self.device = "cpu"
            self.dtype = torch.float32
            gpu_guard.release()
            model = bundle.get_model().to("cpu").eval()
        if self.dtype == torch.float16:
            model = model.half()
        # torch.compile (T1.4), amortised over every job. Only viable when
        # triton is present (not on Windows CUDA); otherwise stay eager.
        if TORCH_COMPILE and kernels.torch_compile_available():
            try:
                model = torch.compile(model, mode="default")
                self._compiled = True
            except Exception as e:  # pragma: no cover - platform dependent
                logger.warning(
                    "torch.compile for Demucs failed, keeping eager: %s", e
                )
                self._compiled = False
        elif TORCH_COMPILE:
            logger.info(
                "torch.compile for Demucs unavailable (no triton); keeping eager."
            )
        self.model = model
        bundle_model = getattr(bundle, "model", None)
        model_sources = getattr(bundle_model, "sources", None)
        self.sources = list(model_sources) if model_sources is not None else None
        self._loaded = True
        logger.info(
            "Vocal separator loaded (dtype=%s%s).",
            self.dtype,
            ", torch.compile" if self._compiled else "",
        )

    def unload(self) -> None:
        self.model = None
        self.sources = None
        self._loaded = False
        self._compiled = False
        gpu_guard.release()

    @torch.inference_mode()
    def separate(
        self,
        waveform: torch.Tensor | PreSeparatedAudio,
        sample_rate: int = 16000,
    ) -> torch.Tensor:
        """Return a vocal stem, or unwrap an explicitly pre-separated stem.

        Args:
            waveform: 1-D mono audio.
            sample_rate: Sample rate of ``waveform`` and of the returned stem.

        Returns:
            A 1-D tensor the same length as ``waveform`` containing the vocals.
        """
        if isinstance(waveform, PreSeparatedAudio):
            if waveform.sample_rate != sample_rate:
                raise ValueError(
                    "pre-separated audio sample rate does not match the requested rate"
                )
            return waveform.waveform
        _validate_separation_input(waveform, sample_rate)
        if _mock_mode():
            # Keep mock end-to-end tests useful without weakening the production
            # contract: return a deterministic placeholder stem that is not the
            # original mix, so Aligner._isolate_vocals still proves the vocal
            # separation boundary was traversed.
            stem = torch.zeros_like(waveform)
            if stem.numel():
                value = torch.finfo(stem.dtype).eps if stem.is_floating_point() else 1
                stem.reshape(-1)[0] = value
            return stem

        import torchaudio

        self.load()
        model = self.model
        if model is None:
            raise RuntimeError("Demucs model is not loaded")
        source_names = list(self.sources or getattr(model, "sources", ()))
        if "vocals" not in source_names:
            raise RuntimeError(f"Demucs model has no vocals stem: {source_names}")
        vocal_index = source_names.index("vocals")

        audio = waveform.detach().float().cpu()
        if audio.ndim > 1:
            audio = audio.mean(dim=0)

        resampled = torchaudio.functional.resample(audio, sample_rate, DEMUCS_SR)

        stereo = _build_stereo_view(resampled, self.device, self.dtype)
        try:
            vocals = self._chunked_forward(stereo, vocal_index)
        except Exception as exc:
            del stereo
            if self.device != "cuda" or not is_cuda_oom(exc):
                raise
            logger.warning(
                "Vocal separator CUDA inference failed; retrying on CPU: %s",
                exc,
            )
            self.unload()
            self._force_cpu = True
            self.load()
            stereo = _build_stereo_view(resampled, self.device, self.dtype)
            try:
                vocals = self._chunked_forward(stereo, vocal_index, batch_size=1)
            finally:
                del stereo
        else:
            del stereo

        original_samples = audio.shape[-1]
        mono = vocals.mean(dim=0).cpu()
        del vocals
        out = torchaudio.functional.resample(mono, DEMUCS_SR, sample_rate)
        del mono
        # Resampling can be a sample or two off; match the caller's length so
        # every downstream timestamp keeps referring to the same instant.
        if out.shape[-1] < original_samples:
            out = torch.nn.functional.pad(
                out, (0, original_samples - out.shape[-1])
            )
        out = out[:original_samples]
        del resampled, audio
        if HPF_ENABLED:
            out = self._highpass(out, sample_rate)
        return out

    @staticmethod
    def _highpass(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """First-order high-pass at ``HPF_CUTOFF_HZ``, zero-phase via filtfilt.

        Sub-bass and mains hum carry into the separated stem as low-frequency
        mud. It rarely changes the alignment, but it inflates the RMS envelope
        everywhere and can masquerade as a voiced frame during onset detection.
        """
        try:
            from scipy.signal import butter, filtfilt
        except Exception:
            return waveform
        nyq = sample_rate / 2.0
        wn = max(1e-3, min(0.99, HPF_CUTOFF_HZ / nyq))
        coefficients = butter(1, wn, btype="high", output="ba")
        if coefficients is None:
            raise RuntimeError("high-pass filter design returned no coefficients")
        b, a = coefficients[0], coefficients[1]
        if waveform.numel() < 9:
            return waveform
        y = filtfilt(b, a, waveform.numpy())
        return torch.from_numpy(np.ascontiguousarray(y)).float()

    def _chunked_forward(
        self,
        stereo: torch.Tensor,
        vocal_index: int,
        *,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        """Run Demucs over long audio in overlapping, cross-faded chunks.

        Chunks are gathered into equal-padded batches of up to ``DEMUCS_BATCH``
        and passed through the model as one ``(B, 2, chunk)`` forward, which
        amortises kernel launches and lets the GPU pipeline the batch. Each
        chunk still gets its own Bartlett cross-fade, so the output is
        bit-for-bit equivalent to the old one-forward-per-chunk loop.
        """
        total = stereo.shape[-1]
        chunk = int(CHUNK_SECONDS * DEMUCS_SR)
        overlap = int(OVERLAP_SECONDS * DEMUCS_SR)
        step = max(1, chunk - overlap)
        min_len = DEMUCS_SR // 10
        batch = max(1, batch_size or DEMUCS_BATCH)

        output = torch.zeros(2, total)
        weight = torch.zeros(total)
        # A triangular window makes overlapping chunks cross-fade, so no chunk
        # boundary produces a step change that looks like an onset.
        window = torch.bartlett_window(chunk, periodic=False).clamp_min(1e-3)

        # Determine only the scalar count up front; keep chunk metadata and
        # padded tensors bounded to one configured model batch at a time.
        chunk_count = 0
        while True:
            start = chunk_count * step
            if start >= total:
                break
            end = min(total, start + chunk)
            if end - start < min_len:
                break
            chunk_count += 1
            if end >= total:
                break

        for batch_start in range(0, chunk_count, batch):
            group: list[tuple[int, int, int]] = []
            pieces: list[torch.Tensor] = []
            for chunk_index in range(batch_start, min(chunk_count, batch_start + batch)):
                start = chunk_index * step
                end = min(total, start + chunk)
                length = end - start
                group.append((start, end, length))
                # ``stereo`` carries a leading batch dim of 1, so index it away
                # to get (2, chunk) pieces and let stack build the bounded batch.
                piece = stereo[0, :, start:end]
                if length < chunk:
                    piece = torch.nn.functional.pad(piece, (0, chunk - length))
                pieces.append(piece)
            batch_audio = torch.stack(pieces, dim=0)
            model = self.model
            if model is None:
                raise RuntimeError("Demucs model is not loaded")
            stems = model(batch_audio)
            del batch_audio, pieces
            try:
                if not isinstance(stems, torch.Tensor) or stems.shape[0] != len(group):
                    raise RuntimeError("Demucs returned a malformed chunk batch")
                for batch_index in range(len(group)):
                    chunk_range = group[batch_index]
                    start = chunk_range[0]
                    end = chunk_range[1]
                    length = chunk_range[2]
                    stem = stems[batch_index]
                    vocals = stem[vocal_index, :, :length].float().cpu()
                    window_part = window[:length]
                    output[:, start:end] += vocals * window_part
                    weight[start:end] += window_part
                    del vocals, window_part, stem
            finally:
                # Do not retain a model batch's device outputs while allocating
                # the next batch's input/output tensors.
                del stems, group

        weight.clamp_min_(1e-6)
        output.div_(weight.unsqueeze(0))
        del weight, window
        return output


_separator: Optional[VocalSeparator] = None


def get_separator() -> VocalSeparator:
    """Get or create the singleton vocal separator."""
    global _separator
    if _separator is None:
        _separator = VocalSeparator()
    return _separator
