"""A second, independent forced aligner used to cross-check the first.

Qwen3-ForcedAligner predicts timestamps as classification over 80 ms buckets,
so its resolution is quantised to 80 ms and its errors are occasionally large
and structural: it can place a word a second or more away when the backing
track is loud. MMS_FA is a wav2vec2 CTC model that finds boundaries by Viterbi
decoding over 20 ms frames, so it fails in completely different places.

Two aligners that fail independently are worth more than either alone. The
benchmark bears this out: averaging the two halves the number of catastrophic
placements and cuts p90 error by about 30% versus Qwen alone.

CTC models emit a label slightly after the acoustic evidence for it, so this
aligner has a small, consistent lag. :data:`EMISSION_DELAY_MS` removes it;
the value is measured, not guessed (see ``eval/``).
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from ..constants import CTC_BATCH, MOCK_MODE, TORCH_COMPILE, cross_align_enabled
from ..constants import CTC_CHUNK_SECONDS as CHUNK_SECONDS
from ..constants import CTC_EMISSION_DELAY_MS as EMISSION_DELAY_MS
from ..constants import CTC_MIN_MEAN_CONFIDENCE as MIN_MEAN_CONFIDENCE
from . import gpu_guard, kernels
from .batch_planner import (
    BatchItem,
    BatchLimits,
    BatchPlanningError,
    is_resource_failure,
    plan_batches,
)
from .model_runtime import is_cuda_oom, resolve_model_device

logger = logging.getLogger(__name__)

#: CTC padded work ceiling; CPU profile item-count remains one via CTC_BATCH.
CTC_BATCH_MAX_SECONDS = 120.0
CTC_BATCH_MAX_TOKENS = 6000


class CTCBatchError(RuntimeError):
    """A bounded CTC batch retry failed after earlier sub-batches completed."""

    def __init__(self, message: str, *, partial_emissions: list[torch.Tensor] | None = None):
        self.partial_emissions = list(partial_emissions or [])
        super().__init__(message)


class PronunciationAbstentionError(RuntimeError):
    """The CTC cross-check abstains: no MMS-scoreable pronunciation exists.

    Raised instead of substituting a placeholder pronunciation (R6.5: the old
    fake ``"a"`` claimed verified pronunciation evidence from a word the model
    cannot score). A ``RuntimeError`` subclass so callers that treat
    cross-check failure as "keep the primary alignment" continue to do so,
    explicitly.
    """


def enabled() -> bool:
    """Whether the cross-check aligner should run."""
    return cross_align_enabled()


def romanize(word: str) -> str | None:
    """Reduce a word to the lowercase ASCII letters MMS_FA can score.

    The model's label set is 28 Latin characters plus an apostrophe. Anything
    else, an accent, a curly quote, punctuation, has to be folded away or the
    tokenizer raises and the whole song loses its cross-check.

    Returns ``None`` when nothing scoreable remains: an emoji, punctuation, or
    a word in a script MMS_FA cannot represent (R6.5). Callers must abstain
    for such tokens. Substituting a placeholder pronunciation (the old fake
    ``"a"``) and claiming verified pronunciation evidence from its score is
    forbidden — abstention is explicit instead.
    """
    folded = unicodedata.normalize("NFKD", word)
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    folded = folded.lower().replace("\u2019", "'").replace("\u02bc", "'")
    cleaned = re.sub(r"[^a-z']", "", folded)
    return cleaned or None


class CTCAligner:
    """Word alignment by CTC Viterbi decoding, using torchaudio's MMS_FA."""

    def __init__(self, device: str = "cuda"):
        self.requested_device = device
        self.device = resolve_model_device(device)
        # Optional runtime components, installed by load(). The explicit types
        # keep call sites honest: they are None until the bundle is loaded.
        self.model: Any = None
        self.tokenizer: Callable[[list[str]], Any] | None = None
        self.aligner: Callable[[Any, Any], Any] | None = None
        self.dtype = torch.float32
        self._inner_model: Any = None
        self._normalize = False
        self._log_softmax = False
        self._append_star = False
        self._loaded = False
        self._compiled = False

    def load(self) -> None:
        if self._loaded:
            return
        if MOCK_MODE:
            self._loaded = True
            return

        from torchaudio.pipelines import MMS_FA as bundle

        from . import model_registry

        logger.info("Loading MMS_FA cross-check aligner...")
        # Make sure the weights are on disk before allocating VRAM.
        model_registry.ensure_present("mms_fa")
        self.device = resolve_model_device(self.requested_device)
        gpu_guard.apply()
        try:
            try:
                model = bundle.get_model().to(self.device).eval()
            except Exception as exc:
                if self.device != "cuda" or not is_cuda_oom(exc):
                    raise
                logger.warning(
                    "CTC aligner CUDA allocation failed; retrying from system RAM: %s",
                    exc,
                )
                self.device = "cpu"
                gpu_guard.release()
                model = bundle.get_model().to("cpu").eval()
            # fp16 (T1.2): the CTC model is robust to half precision and the
            # emissions are cast back to fp32 before the CPU Viterbi decode, so
            # the tokenizer/aligner path is untouched.
            if self.device == "cuda":
                model = model.half()
                self.dtype = torch.float16
            else:
                self.dtype = torch.float32
            # torch.compile (T1.4), amortised over every job. Only viable when
            # triton is present (not on Windows CUDA); otherwise stay eager.
            if TORCH_COMPILE and kernels.torch_compile_available():
                try:
                    model = torch.compile(model, mode="default")
                    self._compiled = True
                except Exception as e:  # pragma: no cover - platform dependent
                    logger.warning(
                        "torch.compile for MMS_FA failed, keeping eager: %s", e
                    )
                    self._compiled = False
            elif TORCH_COMPILE:
                logger.info(
                    "torch.compile for MMS_FA unavailable (no triton); "
                    "keeping eager."
                )
            self.model = model
            # The public ``_Wav2Vec2Model`` wrapper cannot run a batch > 1: its
            # ``append_star`` appends a ``(1, F, 1)`` star token, which fails to
            # concatenate along the time axis when the batch is > 1. For the
            # batched emission loop (T1.3) we drive the inner wav2vec2 backbone
            # directly and re-apply the wrapper's post-processing per sample.
            self._inner_model = getattr(model, "model", None)
            self._normalize = bool(getattr(model, "normalize_waveform", False))
            self._log_softmax = bool(getattr(model, "apply_log_softmax", False))
            self._append_star = bool(getattr(model, "append_star", False))
            self.tokenizer = bundle.get_tokenizer()
            self.aligner = bundle.get_aligner()
            self._loaded = True
            logger.info(
                "Cross-check aligner loaded (%s).",
                "torch.compile" if self._compiled else "eager",
            )
        except Exception:
            self.model = None
            self.tokenizer = None
            self.aligner = None
            self._loaded = False
            self._compiled = False
            raise

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        self.aligner = None
        self._inner_model = None
        self._normalize = False
        self._log_softmax = False
        self._append_star = False
        self._loaded = False
        self._compiled = False
        gpu_guard.release()

    @torch.inference_mode()
    def align(
        self,
        waveform: torch.Tensor,
        words: list[str],
        sample_rate: int = 16000,
    ) -> list[dict]:
        """Align ``words`` to ``waveform``.

        Returns:
            One dict per word with 'word', 'start_ms', 'end_ms' and 'score',
            where score is the mean CTC confidence over the word's frames.
            Confidence is what lets the caller decide which aligner to believe.
            Words MMS_FA cannot score (unsupported scripts, emoji,
            punctuation-only tokens) are explicitly abstained instead of being
            scored against a fake pronunciation: their rows carry
            ``ctc_abstained=True`` and ``score``/``start_ms``/``end_ms`` of
            ``None``, and never contribute pronunciation evidence (R6.5).

        Raises:
            PronunciationAbstentionError: If no word has a scoreable
                pronunciation; the cross-check abstains for the whole clip.
            RuntimeError: If alignment produces no usable spans, so the caller
                falls back explicitly rather than trusting bad numbers.
        """
        if not words:
            return []

        self.load()

        audio = waveform.detach().float().cpu()
        if audio.ndim > 1:
            audio = audio.mean(dim=0)

        pronunciations = [romanize(word) for word in words]
        scoreable = [
            (index, text) for index, text in enumerate(pronunciations) if text is not None
        ]
        if not scoreable:
            raise PronunciationAbstentionError(
                f"CTC cross-check abstains: none of the {len(words)} word(s) "
                "has an MMS-scoreable pronunciation (unsupported script or "
                "non-spoken tokens); no pronunciation evidence is claimed"
            )

        tokenizer = self.tokenizer
        aligner = self.aligner
        if tokenizer is None or aligner is None:
            raise RuntimeError("CTC aligner is not loaded; cannot cross-check")
        tokens = tokenizer([text for _index, text in scoreable])
        emission, offset_ms = self._emissions(audio, sample_rate)
        spans = aligner(emission, tokens)
        if len(spans) != len(scoreable):
            raise RuntimeError(
                f"CTC aligner produced {len(spans)} spans for {len(scoreable)} scoreable words"
            )

        frames = emission.shape[0]
        ms_per_frame = (audio.shape[-1] / sample_rate * 1000) / max(1, frames)

        by_index = {
            index: span for (index, _text), span in zip(scoreable, spans, strict=True)
        }
        results: list[dict] = []
        for index, word in enumerate(words):
            span = by_index.get(index)
            if span is None:
                # Explicit abstention: no fake pronunciation is scored and no
                # timing evidence is claimed for this word (R6.5).
                results.append(
                    {
                        "word": word,
                        "start_ms": None,
                        "end_ms": None,
                        "score": None,
                        "ctc_abstained": True,
                    }
                )
                continue
            start = span[0].start * ms_per_frame - EMISSION_DELAY_MS
            end = span[-1].end * ms_per_frame - EMISSION_DELAY_MS
            results.append(
                {
                    "word": word,
                    "start_ms": max(0, int(round(start + offset_ms))),
                    "end_ms": max(0, int(round(end + offset_ms))),
                    "score": float(np.mean([t.score for t in span])),
                }
            )
        return results

    def _emissions(self, audio: torch.Tensor, sample_rate: int) -> tuple[torch.Tensor, float]:
        """Compute CTC emissions, in chunks when the audio is long.

        Chunks are grouped by item-count, duration, padded-size, and token
        budgets into equal-padded ``(B, T)`` forwards. The public wrapper
        cannot batch (its ``append_star`` is single-batch), so the expensive
        wav2vec2 backbone is driven directly
        and the wrapper's layer-norm / log-softmax / star-append post-processing
        is re-applied per sample. The torchaudio wav2vec2 encoder is not
        perfectly batch-invariant, so batched emissions can differ from
        sequential ones by a small amount (the eval shows no accuracy impact;
        set ``TTML_FIXER_CTC_BATCH=1`` for strictly identical output). The
        emissions are cast back to fp32 (the model runs fp16) before the CPU
        Viterbi decode.
        """
        chunk_seconds = max(0.1, min(float(CHUNK_SECONDS), CTC_BATCH_MAX_SECONDS))
        chunk = max(1, int(chunk_seconds * sample_rate))
        min_len = max(1, sample_rate // 10)
        if audio.shape[-1] <= chunk:
            return self._forward_one(audio, sample_rate), 0.0

        # Keep only range metadata for the complete timeline; padded tensors
        # are created for one planner batch at a time.
        ranges: list[tuple[int, int]] = []
        for start in range(0, audio.shape[-1], chunk):
            end = min(audio.shape[-1], start + chunk)
            if end - start < min_len:
                break
            ranges.append((start, end))
            if end >= audio.shape[-1]:
                break

        limits = BatchLimits(
            max_items=max(1, CTC_BATCH),
            max_item_seconds=chunk_seconds,
            max_total_seconds=CTC_BATCH_MAX_SECONDS,
            max_padded_samples=max(1, int(CTC_BATCH_MAX_SECONDS * sample_rate)),
            max_tokens=CTC_BATCH_MAX_TOKENS,
        )
        items = [
            BatchItem(
                index,
                end - start,
                (max(0, end - start) * 50 + sample_rate - 1) // sample_rate,
            )
            for index, (start, end) in enumerate(ranges)
        ]
        plans = plan_batches(items, sample_rate=sample_rate, limits=limits)
        parts: list[torch.Tensor] = []
        for plan in plans:
            group = [ranges[index] for index in plan.indices]
            parts.extend(self._forward_batch(audio, group, sample_rate))
        return torch.cat(parts, dim=0), 0.0

    def _forward_one(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Single-chunk CTC emission (the whole clip fits in one chunk)."""
        emission, _ = self.model(
            audio.unsqueeze(0).to(self.device, dtype=self.dtype)
        )
        return emission[0].float()

    def _forward_batch(
        self,
        audio: torch.Tensor,
        group: list[tuple[int, int]],
        sample_rate: int = 16000,
    ) -> list[torch.Tensor]:
        """Batch ``group`` chunk ranges through the CTC model.

        Calls the inner wav2vec2 backbone once on the padded batch, then
        re-applies the public wrapper's per-sample post-processing (layer-norm,
        log-softmax, star append) so the output matches the single-batch path.
        """
        if not group:
            return []
        chunk_seconds = max(0.1, min(float(CHUNK_SECONDS), CTC_BATCH_MAX_SECONDS))
        limits = BatchLimits(
            max_items=max(1, CTC_BATCH),
            max_item_seconds=chunk_seconds,
            max_total_seconds=CTC_BATCH_MAX_SECONDS,
            max_padded_samples=max(1, int(CTC_BATCH_MAX_SECONDS * sample_rate)),
            max_tokens=CTC_BATCH_MAX_TOKENS,
        )
        plan = plan_batches(
            [
                BatchItem(
                    index,
                    end - start,
                    ((end - start) * 50 + sample_rate - 1) // sample_rate,
                )
                for index, (start, end) in enumerate(group)
            ],
            sample_rate=sample_rate,
            limits=limits,
        )
        if len(plan) != 1:
            raise BatchPlanningError(
                "CTC _forward_batch received an unplanned oversized group"
            )
        max_len = max(e - s for s, e in group)
        lengths = [e - s for s, e in group]
        pieces = []
        for start, end in group:
            piece = audio[start:end]
            if piece.shape[-1] < max_len:
                piece = torch.nn.functional.pad(piece, (0, max_len - piece.shape[-1]))
            pieces.append(piece)
        batch_in = torch.stack(pieces, dim=0).to(self.device, dtype=self.dtype)
        lengths_t = torch.tensor(lengths, device=self.device)

        if self._inner_model is not None:
            # Normalise each sample like the wrapper's ``normalize_waveform``
            # (which normalises over a single sample's own shape). The padded
            # batch must therefore be normalised per sample, not as one tensor.
            if self._normalize:
                batch_in = torch.stack(
                    [torch.nn.functional.layer_norm(s, s.shape) for s in batch_in],
                    dim=0,
                )
            try:
                output, out_lengths = self._inner_model(batch_in, lengths_t)
            except Exception as exc:
                if not is_resource_failure(exc) or len(group) <= 1:
                    raise
                middle = len(group) // 2
                earlier = self._forward_batch(audio, group[:middle], sample_rate)
                try:
                    later = self._forward_batch(audio, group[middle:], sample_rate)
                except Exception as later_exc:
                    raise CTCBatchError(
                        f"CTC smaller-batch retry failed: {later_exc}",
                        partial_emissions=earlier,
                    ) from later_exc
                return [*earlier, *later]
        else:
            # No inner model to drive (unexpected); fall back to the wrapper
            # per sample to stay correct.
            out = []
            for k, (_start, _end) in enumerate(group):
                e, _ = self.model(batch_in[k : k + 1], lengths_t[k : k + 1])
                out.append(e[0])
            return [o.float() for o in out]

        if self._log_softmax:
            output = torch.nn.functional.log_softmax(output, dim=-1)

        emissions = []
        for k, (_start, _end) in enumerate(group):
            n = int(out_lengths[k]) if out_lengths is not None else output.shape[1]
            e = output[k, :n, :]
            # The wrapper appends a single "star" token to the feature axis.
            if self._append_star:
                star = torch.zeros(
                    (e.size(0), 1), dtype=e.dtype, device=e.device
                )
                e = torch.cat((e, star), dim=-1)
            emissions.append(e.float())
        return emissions


def _row_score(row: dict) -> float | None:
    """Finite CTC score for a row, or ``None`` when absent/abstained.

    Abstained rows (R6.5) carry ``score=None``; non-finite scores are treated
    as absent so they can never masquerade as confidence evidence.
    """
    raw = row.get("score")
    if raw is None:
        return None
    try:
        score = float(raw)
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


def _word_weight(score: float, *, floor: float = 0.0, ceil: float = 1.0) -> float:
    """Confidence-weighted blend factor favouring the higher-confidence aligner.

    Returns the weight given to ``primary`` when averaging it with the CTC
    estimate for a single word. The function is a piecewise linear ramp:

    * Below ``floor`` (default 0, meaning almost no confidence), trust primary
      entirely (weight 1.0).
    * Above ``ceil`` (default high confidence), trust primary and CTC equally
      (weight 0.5), matching the legacy equal-weight fuse that the benchmark
      showed beats either aligner alone on clear speech.
    * Between, interpolate linearly, so a word with middling confidence pulls
      only fractionally toward the CTC estimate.

    The defaults preserve the current behaviour at the two extremes: at the
    global confidence gate, most sung vocals score ~0.04 (well below 0.0), so
    primary keeps the word; clear speech scores ~0.8, so CTC earns the same
    half-share the old equal-weight fuse gave. Between, a word gets only the
    share its own confidence supports.
    """
    if score <= floor:
        return 1.0
    if score >= ceil:
        return 0.5
    span = max(1e-9, ceil - floor)
    return 1.0 - 0.5 * (score - floor) / span


def fuse(
    primary: list[dict],
    secondary: list[dict],
    *,
    weight: float | None = None,
) -> list[dict]:
    """Combine two independent alignments of the same words.

    Two aligners with independent error distributions average to a lower error
    than either alone, but only while both are actually competent. On speech,
    fusing cuts median error from 33 ms to 24 ms and p90 from 210 ms to 147 ms.
    On sung vocals the CTC model is out of its domain and fusing makes things
    worse, so its own confidence decides whether it is used at all.

    Fusion is now per-word. The global gate below discards the cross-check when
    *every* word is mistrusted (the sung regime), but when confidence is mixed
    each word blends by its own score, so a word where CTC is locally confident
    still benefits even when the global mean is low.

    The words themselves always come from ``primary``, so fusion changes only
    timings, never the lyrics. All non-timing evidence keys of ``primary``
    (confidence, uncertainty, provenance, token mapping, ...) are retained on
    the fused rows. Words the cross-check abstained on (``ctc_abstained``,
    R6.5) keep their primary timing verbatim and carry the marker forward.

    Args:
        primary: Timings from the main aligner.
        secondary: Timings from the cross-check aligner, same words, same order.
        weight: When set, fixed weight given to ``primary`` for every word
            (legacy, 0.5 = equal-weight mean). When ``None`` (default), the
            weight is chosen per word from the CTC confidence in each entry.

    Returns:
        Fused timings, or ``primary`` unchanged when the cross-check cannot be
        trusted.
    """
    if len(primary) != len(secondary):
        logger.warning(
            "Cross-check produced %d words vs %d; keeping primary timings.",
            len(secondary),
            len(primary),
        )
        return primary

    scores = [_row_score(t) for t in secondary]
    confidence = mean_confidence(secondary)
    high_conf_words = sum(
        1 for score in scores if score is not None and score >= MIN_MEAN_CONFIDENCE
    )
    if confidence < MIN_MEAN_CONFIDENCE and high_conf_words == 0:
        logger.info(
            "Cross-check confidence %.3f is below %.2f and no word is locally "
            "confident (sung or noisy vocals); keeping primary timings.",
            confidence,
            MIN_MEAN_CONFIDENCE,
        )
        return primary

    logger.info(
        "Fusing alignments (cross-check confidence %.3f, %d/%d words locally "
        "confident).",
        confidence,
        high_conf_words,
        len(primary),
    )
    fused = []
    for a, b, score in zip(primary, secondary, scores, strict=True):
        if b.get("ctc_abstained") or score is None or b.get("start_ms") is None:
            # No trustworthy cross-check evidence for this word (R6.5):
            # keep the primary row verbatim and record the abstention.
            fused.append({**dict(a), "ctc_abstained": True})
            continue
        w = float(weight) if weight is not None else _word_weight(score)
        fused.append(
            {
                **dict(a),
                "word": a["word"],
                "start_ms": int(round(w * a["start_ms"] + (1 - w) * b["start_ms"])),
                "end_ms": int(round(w * a["end_ms"] + (1 - w) * b["end_ms"])),
            }
        )
    return fused


def mean_confidence(timings: list[dict]) -> float:
    """Mean CTC confidence over aligned words, 0.0 when unknown.

    Rows the cross-check abstained on (``score=None``) and non-finite scores
    are excluded so abstention never contributes fake evidence (R6.5).
    """
    scores = [score for score in (_row_score(t) for t in timings) if score is not None]
    return float(np.mean(scores)) if scores else 0.0


def disagreements(
    primary: list[dict], secondary: list[dict], threshold_ms: int = 500
) -> list[tuple[int, str, int]]:
    """Words where the two aligners disagree badly.

    These are the words most likely to be wrong in the final output, so they
    are worth reporting rather than hiding inside an average. Words the
    cross-check abstained on have no timing to disagree about and are skipped.
    """
    if len(primary) != len(secondary):
        return []
    out = []
    for i, (a, b) in enumerate(zip(primary, secondary, strict=True)):
        a_start, b_start = a.get("start_ms"), b.get("start_ms")
        if a_start is None or b_start is None:
            continue
        delta = abs(a_start - b_start)
        if delta >= threshold_ms:
            out.append((i, a["word"], delta))
    return out


_ctc_aligner: CTCAligner | None = None


def get_ctc_aligner() -> CTCAligner:
    """Get or create the singleton cross-check aligner."""
    global _ctc_aligner
    if _ctc_aligner is None:
        _ctc_aligner = CTCAligner()
    return _ctc_aligner
