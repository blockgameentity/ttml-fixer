"""Qwen3-ASR-1.7B transcription service.

Transcribes audio to text when lyrics are not provided by the user.

Uses the official ``qwen-asr`` package rather than raw ``transformers``: the
published checkpoints store tensors under a ``thinker.*`` prefix that
``AutoModelForSpeechSeq2Seq`` cannot map, which silently yields a randomly
initialised model and garbage output.

Set TTML_FIXER_MOCK_MODELS=true to use mock implementations without downloading models.
"""

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .. import config as config_module
from ..constants import ASR_MAX_NEW_TOKENS as MAX_NEW_TOKENS
from ..constants import ASR_MODEL_ID as DEFAULT_MODEL_ID
from ..constants import MOCK_MODE
from . import gpu_guard
from .batch_planner import (
    BatchItem,
    BatchLimits,
    is_resource_failure,
    plan_batches,
)
from .model_runtime import is_cuda_oom, resolve_model_device

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranscriptionResult:
    """Text plus the language Qwen detected from the song audio.

    ``is_acoustic`` marks whether the transcript derives from real acoustic
    inference (R6.4): mock output is ``False`` and must stay marked
    non-acoustic/degraded so trusted-cache rules (R5) can refuse it.
    """

    text: str
    language: str | None = None
    is_acoustic: bool = True

# ---------------------------------------------------------------------------
# Long-audio chunking (T3.2)
# ---------------------------------------------------------------------------
# Qwen3-ASR generates at most ``MAX_NEW_TOKENS`` (1024) tokens per call, so a
# long song fed whole can truncate: the generation budget runs out and the tail
# of the transcript is silently lost. We split audio into ~60-90s chunks at
# silent gaps and transcribe them in one batched call (``transcribe`` accepts a
# list of audios and batches them internally), which both bounds tokens per
# chunk and parallelises the autoregressive decoding across chunks.
#
#: Target seconds per chunk. Kept within the plan's 60-90s window so each chunk
#: stays comfortably under the 1024-token generation budget.
ASR_TARGET_CHUNK_SECONDS = 75.0

#: Hard ceiling on any single chunk. A tail that no silent gap can break is
#: split at this length so no chunk ever approaches the generation limit.
ASR_MAX_CHUNK_SECONDS = 90.0

#: Keep any single-call transcript within the chunk duration ceiling. Longer
#: audio is segmented before the first model request.
ASR_CHUNK_THRESHOLD_SECONDS = ASR_MAX_CHUNK_SECONDS

#: Bound padded batch work independently of the number of planned chunks.
ASR_BATCH_MAX_SECONDS = 120.0


class Transcriber:
    """Speech-to-text transcription using Qwen3-ASR."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cuda"):
        self.model_id = model_id
        self.requested_device = device
        self.device = resolve_model_device(device)
        self.model: Any = None
        self.max_batch_items = config_module.settings().batch_item_count
        self._loaded = False

    def load(self):
        """Load the ASR model."""
        if self._loaded:
            return
        if MOCK_MODE:
            logger.info("Mock mode: skipping transcriber model load")
            self._loaded = True
            return

        self.device = resolve_model_device(self.requested_device)
        logger.info(f"Loading transcriber model {self.model_id} on {self.device}...")
        try:
            from . import model_registry

            # Make sure the weights are on disk before allocating VRAM.
            model_registry.ensure_present("asr")

            from qwen_asr import Qwen3ASRModel

            # Bound VRAM before allocating so the display server keeps its
            # reserve even if this model is larger than expected.
            gpu_guard.apply()

            try:
                self.model = Qwen3ASRModel.from_pretrained(
                    self.model_id,
                    dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
                    device_map="cuda:0" if self.device == "cuda" else "cpu",
                    max_new_tokens=MAX_NEW_TOKENS,
                    max_inference_batch_size=self.max_batch_items,
                )
            except Exception as exc:
                if self.device != "cuda" or not is_cuda_oom(exc):
                    raise
                logger.warning(
                    "Transcriber CUDA allocation failed; retrying from system RAM: %s",
                    exc,
                )
                self.device = "cpu"
                self.model = None
                gpu_guard.release()
                self.model = Qwen3ASRModel.from_pretrained(
                    self.model_id,
                    dtype=torch.float32,
                    device_map="cpu",
                    max_new_tokens=MAX_NEW_TOKENS,
                    max_inference_batch_size=self.max_batch_items,
                )
            self._loaded = True
            logger.info("Transcriber model loaded.")
        except Exception as e:
            logger.error(f"Failed to load transcriber model: {e}")
            self.unload()
            raise

    def unload(self):
        """Drop the model and return its VRAM to the driver."""
        self.model = None
        self._loaded = False
        gpu_guard.release()

    def transcribe(
        self, waveform: torch.Tensor, sample_rate: int = 16000
    ) -> str:
        """Transcribe audio to text.

        Args:
            waveform: 1-D tensor of audio samples.
            sample_rate: Sample rate of ``waveform``.

        Returns:
            Transcribed text.

        Prefer :meth:`transcribe_result` whenever the detected language is
        needed (R6.5): this wrapper discards it, and a second transcription
        just to populate language metadata must never be run.

        Raises:
            RuntimeError: If the model returns no transcript, so the caller can
                fall back explicitly instead of silently proceeding.

        Long audio is split at silent gaps into ~60-90s chunks and transcribed
        in one batched call (T3.2). Short audio stays on the single-call path
        so latency does not regress.
        """
        return self.transcribe_result(waveform, sample_rate).text

    def transcribe_result(
        self, waveform: torch.Tensor, sample_rate: int = 16000
    ) -> TranscriptionResult:
        """Transcribe audio and retain Qwen's automatic language detection.

        This is the single-ASR-pass entry point for supplied-lyrics
        reconciliation (R6.5): the language detected here is reused as
        metadata instead of transcribing again.

        ``language=None`` is deliberately passed to every Qwen ASR call. For a
        chunked song, the dominant language is selected by transcribed text
        length so an instrumental or very short foreign-language interjection
        does not override the main vocal language.
        """
        if MOCK_MODE:
            return TranscriptionResult(
                "[Mock transcription - enable real models for actual transcription]",
                is_acoustic=False,
            )

        self.load()

        audio = waveform.detach().cpu().float().numpy()
        if audio.ndim > 1:
            audio = audio.mean(axis=0)

        duration_s = audio.shape[0] / sample_rate
        if duration_s <= ASR_CHUNK_THRESHOLD_SECONDS:
            return self._transcribe_once(audio, sample_rate)

        ranges = self._chunk_ranges(audio, sample_rate)
        logger.info(
            "Audio is %.1fs, beyond the %.0fs single-call budget; transcribing "
            "in %d chunk(s) of ~%.0fs across bounded model batches.",
            duration_s,
            ASR_CHUNK_THRESHOLD_SECONDS,
            len(ranges),
            ASR_TARGET_CHUNK_SECONDS,
        )
        parts = self._transcribe_chunks(audio, sample_rate, ranges)
        voiced_parts = [part for part in parts if part.text]
        if not voiced_parts:
            raise RuntimeError("Transcriber returned an empty transcript")
        return TranscriptionResult(
            text=" ".join(part.text for part in voiced_parts),
            language=self._dominant_language(voiced_parts),
        )

    def _require_model(self) -> Any:
        """Return the loaded Qwen adapter or fail before an accidental retry."""
        model = self.model
        if model is None:
            raise RuntimeError("Transcriber model is not loaded")
        return model

    def _transcribe_once(
        self, audio: np.ndarray, sample_rate: int
    ) -> TranscriptionResult:
        """Run one transcribe call over the whole clip (short-song path)."""
        model = self._require_model()
        results = model.transcribe(
            audio=(audio.astype(np.float32), sample_rate),
            language=None,  # auto-detect
        )
        if not results:
            raise RuntimeError("Transcriber returned no results")

        text = (getattr(results[0], "text", "") or "").strip()
        if not text:
            raise RuntimeError("Transcriber returned an empty transcript")
        return TranscriptionResult(
            text=text,
            language=self._result_language(results[0]),
        )

    def _transcribe_chunks(
        self,
        audio: np.ndarray,
        sample_rate: int,
        ranges: list[tuple[int, int]],
    ) -> list[TranscriptionResult]:
        """Transcribe chunks in planned, order-preserving bounded batches.

        The locked ``qwen-asr==0.0.6`` implementation accepts the list as-is
        for input normalization and sends it to its internal inference batcher
        (default ceiling 32). We set ``max_inference_batch_size`` to this
        deployment's effective item limit at model load and independently
        bound every outer call here. This wrapper is the tested ceiling; no
        model-weight or network probe is needed.

        Blank chunk outputs remain in their original indexed position so later
        nonblank text is never reassociated with a different chunk. They are
        filtered only when joining the final transcript.
        """
        if not ranges:
            return []
        max_batch_seconds = ASR_BATCH_MAX_SECONDS
        max_tokens = max(1, self.max_batch_items) * max(1, MAX_NEW_TOKENS)
        limits = BatchLimits(
            max_items=max(1, self.max_batch_items),
            max_item_seconds=ASR_MAX_CHUNK_SECONDS,
            max_total_seconds=max_batch_seconds,
            max_padded_samples=max(1, int(max_batch_seconds * sample_rate)),
            max_tokens=max_tokens,
        )
        items = [
            BatchItem(index, end - start, MAX_NEW_TOKENS)
            for index, (start, end) in enumerate(ranges)
        ]
        plans = plan_batches(items, sample_rate=sample_rate, limits=limits)
        ordered: list[TranscriptionResult | None] = [None] * len(ranges)

        def transcribe_indices(indices: tuple[int, ...]) -> None:
            audios = [
                (audio[ranges[index][0] : ranges[index][1]].astype(np.float32), sample_rate)
                for index in indices
            ]
            try:
                results = self._require_model().transcribe(audio=audios, language=None)
            except Exception as exc:
                if not is_resource_failure(exc) or len(indices) <= 1:
                    raise
                midpoint = len(indices) // 2
                transcribe_indices(indices[:midpoint])
                transcribe_indices(indices[midpoint:])
                return
            if results is None or len(results) != len(indices):
                raise RuntimeError(
                    "Transcriber returned no or partial chunk results "
                    f"({0 if results is None else len(results)} for {len(indices)})"
                )
            for index, result in zip(indices, results, strict=True):
                ordered[index] = TranscriptionResult(
                    text=(getattr(result, "text", "") or "").strip(),
                    language=self._result_language(result),
                )

        for plan in plans:
            transcribe_indices(plan.indices)
        if any(part is None for part in ordered):
            raise RuntimeError("Transcriber left a planned chunk result unmapped")
        return [part for part in ordered if part is not None]

    @staticmethod
    def _result_language(result) -> str | None:
        """Return a clean detected-language label from one Qwen result."""
        language = getattr(result, "language", None)
        if language is None:
            return None
        language = str(language).strip()
        return language or None

    @staticmethod
    def _dominant_language(parts: list[TranscriptionResult]) -> str | None:
        """Choose the main detected language across independently decoded chunks."""
        weights: dict[str, int] = {}
        labels: dict[str, str] = {}
        for part in parts:
            if not part.language:
                continue
            detected = [
                label.strip() for label in part.language.split(",") if label.strip()
            ]
            for label in detected:
                key = label.casefold()
                labels.setdefault(key, label)
                weights[key] = weights.get(key, 0) + max(1, len(part.text))
        if not weights:
            return None
        winner = max(weights, key=lambda key: weights[key])
        if len(weights) > 1:
            logger.info(
                "ASR detected multiple chunk languages %s; using dominant %s.",
                ", ".join(labels[key] for key in weights),
                labels[winner],
            )
        return labels[winner]

    @staticmethod
    def _silence_split_points(
        audio: np.ndarray, sample_rate: int, target_seconds: float
    ) -> list[int]:
        """Return candidate chunk boundary sample indices near silence.

        Mirrors ``aligner._silence_split_points`` but takes the target chunk
        duration as a parameter, so ASR can chunk at ~60-90s rather than the
        aligner's fixed 180s. Uses the same energy envelope / voiced floor, so
        boundaries land in genuine silent gaps.
        """
        from . import onsets as onsets_mod

        hop = max(1, int(sample_rate * onsets_mod.FRAME_MS / 1000))
        envelope = onsets_mod.energy_envelope(audio, sample_rate)
        if envelope.size < 4:
            return []
        quiet = envelope < onsets_mod.VOICED_FLOOR * 0.5
        # Candidate middle-ish quiet frames spaced by the chunk size.
        target_frames = int(target_seconds * 1000 / onsets_mod.FRAME_MS)
        points_frames: list[int] = []
        i = target_frames
        while i < envelope.size - target_frames:
            lo = max(0, i - 150)
            hi = min(envelope.size, i + 150)
            local_q = np.where(quiet[lo:hi])[0]
            if local_q.size:
                # Frame index of the quietest spot in the neighbourhood.
                rel = int(local_q[np.argmin(envelope[lo:hi][local_q])])
                pick = lo + rel
                points_frames.append(pick)
                i = pick + target_frames
            else:
                i += 200
        points_samples = [int(f * hop) for f in points_frames]
        return [s for s in points_samples if 0 < s < audio.shape[0]]

    def _chunk_ranges(
        self, audio: np.ndarray, sample_rate: int
    ) -> list[tuple[int, int]]:
        """Return (start, end) sample ranges covering ``audio``, split at silence.

        Candidate silent boundaries are found every ``ASR_TARGET_CHUNK_SECONDS``;
        each range is then kept within ``ASR_MAX_CHUNK_SECONDS``, preferring a
        real silent gap near the cut and falling back to a uniform split when
        none exists (rare for music, but it keeps tokens per chunk bounded and
        so guarantees no chunk truncates).
        """
        n = audio.shape[0]
        max_samples = int(ASR_MAX_CHUNK_SECONDS * sample_rate)
        if n <= max_samples:
            return [(0, n)]

        boundaries = self._silence_split_points(
            audio, sample_rate, ASR_TARGET_CHUNK_SECONDS
        )
        ranges: list[tuple[int, int]] = []
        start = 0
        while n - start > max_samples:
            end = start + max_samples
            # Look for a real silence boundary within the window [target/2, max].
            lo = start + int(0.5 * ASR_TARGET_CHUNK_SECONDS * sample_rate)
            candidates = [b for b in boundaries if lo <= b <= end]
            boundary = max(candidates, default=end)
            ranges.append((start, boundary))
            start = boundary
        if n > start:
            ranges.append((start, n))
        return ranges


_transcriber: Transcriber | None = None


def get_transcriber(model_id: str | None = None) -> Transcriber:
    """Get or create a singleton transcriber instance."""
    global _transcriber
    if _transcriber is None:
        _transcriber = Transcriber(model_id=model_id or DEFAULT_MODEL_ID)
    return _transcriber
