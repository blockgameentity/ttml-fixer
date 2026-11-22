"""Features and a tiny self-contained learned scorer for lyric line breaks.

This module intentionally has no downloaded model or dataset dependency. The
learned scorer is a small CPU XGBoost model. It is bootstrapped from synthetic
line-boundary examples at first use and can be adapted from source lines that
the normal pipeline already receives. It is a prior, not a claim of having
been trained on a representative public corpus.

The formatter still owns the constrained dynamic program.  This module only
answers the local question: "how plausible is a break before this word?"
"""

from __future__ import annotations

import math
import random
import re
import threading
import unicodedata
from typing import Iterable, Sequence

_TERMINAL_PUNCTUATION = re.compile(r"[.!?…。！？]$")
_SOFT_PUNCTUATION = re.compile(r"[,;:，；：]$")
_WORD_RE = re.compile(r"[\w']+", re.UNICODE)

# These are deliberately conservative.  Breaking after or before these words
# is usually less readable in lyric display, but the score is soft and never a
# hard language-specific constraint.
_FUNCTION_WORDS = frozenset(
    "a an and are as at be but by for from had has have he her him his i if in "
    "is it me my nor of on or our she so than that the their them there they "
    "this to us was we were what when which who will with you your".split()
)


def _number(value: object, default: float = 0.0) -> float:
    # ``float()`` accepts only numbers, strings and buffers; narrow explicitly
    # so unrelated objects fall back instead of raising.
    if not isinstance(value, (int, float, str, bytes, bytearray)):
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _word_text(word: object) -> str:
    return str(word or "").strip()


def _normalised_token(word: object) -> str:
    match = _WORD_RE.search(_word_text(word).casefold())
    return match.group(0) if match else ""


def display_width(value: object) -> int:
    """Approximate terminal/display width without an optional dependency."""
    width = 0
    for char in _word_text(value):
        if unicodedata.combining(char):
            continue
        if unicodedata.east_asian_width(char) in {"W", "F"}:
            width += 2
        else:
            width += 1
    return max(1, width)


def line_display_width(words: Sequence[dict]) -> int:
    """Return width including one separating space between words."""
    if not words:
        return 0
    return sum(display_width(word.get("word", "")) for word in words) + len(words) - 1


def _safe_interval(word: dict) -> tuple[float, float]:
    start = max(0.0, _number(word.get("start_ms"), 0.0))
    end = max(start + 1.0, _number(word.get("end_ms"), start + 1.0))
    return start, end


def _gap_ms(words: Sequence[dict], break_index: int) -> float:
    if break_index <= 0 or break_index >= len(words):
        return 0.0
    _start, previous_end = _safe_interval(words[break_index - 1])
    current_start, _end = _safe_interval(words[break_index])
    return max(0.0, current_start - previous_end)


def boundary_features(
    word_timings: Sequence[dict], break_index: int, gap_ms: float = 700.0
) -> tuple[float, ...]:
    """Build a compact, normalized feature vector for one candidate break.

    The order is part of the tiny model's feature contract. All features are
    bounded or normalized so the optimizer remains stable.
    """
    if break_index <= 0 or break_index >= len(word_timings):
        return (0.0,) * 14

    previous = word_timings[break_index - 1]
    current = word_timings[break_index]
    previous_text = _word_text(previous.get("word", ""))
    current_text = _word_text(current.get("word", ""))
    previous_token = _normalised_token(previous_text)
    current_token = _normalised_token(current_text)
    gap = _gap_ms(word_timings, break_index)
    scale = max(1.0, float(gap_ms))
    previous_start, previous_end = _safe_interval(previous)
    current_start, current_end = _safe_interval(current)
    del current_start, current_end

    # 0-1: gap shape, retaining both a linear short-gap signal and a saturated
    # long-gap signal for instrumental passages.
    gap_ratio = min(4.0, gap / scale)
    gap_curve = math.tanh(gap / scale)
    terminal = 1.0 if _TERMINAL_PUNCTUATION.search(previous_text) else 0.0
    soft = 1.0 if _SOFT_PUNCTUATION.search(previous_text) else 0.0
    previous_function = 1.0 if previous_token in _FUNCTION_WORDS else 0.0
    current_function = 1.0 if current_token in _FUNCTION_WORDS else 0.0
    capitalization = 1.0 if current_text[:1].isupper() else 0.0
    previous_width = min(1.0, display_width(previous_text) / 24.0)
    current_width = min(1.0, display_width(current_text) / 24.0)
    duration_ratio = min(4.0, max(0.0, (previous_end - previous_start) / scale))
    confidence = min(1.0, max(0.0, _number(previous.get("confidence"), 1.0)))
    uncertainty = min(1.0, max(0.0, _number(previous.get("uncertainty_ms"), 0.0) / 1000.0))
    onset = min(
        1.0, max(0.0, _number(current.get("onset_score", current.get("boundary_score")), 0.0))
    )
    beat = min(
        1.0, max(0.0, _number(current.get("beat_strength", current.get("downbeat_score")), 0.0))
    )
    return (
        gap_ratio,
        gap_curve,
        terminal,
        soft,
        previous_function,
        current_function,
        capitalization,
        previous_width,
        current_width,
        duration_ratio,
        confidence,
        uncertainty,
        onset,
        beat,
    )


class XGBoostBoundaryModel:
    """Small CPU XGBoost model trained from bootstrap and observed examples."""

    FEATURE_COUNT = 14
    MAX_TRAINING_ROWS = 12_000

    def __init__(self) -> None:
        self._model = None
        self._rows: list[tuple[tuple[float, ...], int]] = []
        self.examples = 0
        self._lock = threading.RLock()
        self._bootstrap()

    def _bootstrap(self) -> None:
        """Create a broad weak prior without downloading a training corpus."""
        rng = random.Random(20260802)
        samples: list[tuple[tuple[float, ...], int]] = []
        for _ in range(480):
            boundary = rng.random() < 0.22
            gap = rng.uniform(0.05, 0.45) if not boundary else rng.uniform(0.7, 2.8)
            punctuation = boundary and rng.random() < 0.48
            soft = boundary and not punctuation and rng.random() < 0.35
            previous_function = rng.random() < 0.18
            current_function = rng.random() < 0.28
            features = (
                min(4.0, gap),
                math.tanh(gap),
                float(punctuation),
                float(soft),
                float(previous_function),
                float(current_function),
                float(rng.random() < 0.3),
                min(1.0, rng.randint(2, 16) / 24.0),
                min(1.0, rng.randint(2, 16) / 24.0),
                min(4.0, rng.uniform(0.2, 1.4)),
                rng.uniform(0.65, 1.0),
                rng.uniform(0.0, 0.25),
                rng.uniform(0.0, 0.4) if boundary else rng.uniform(0.0, 0.15),
                rng.uniform(0.0, 0.5) if boundary else rng.uniform(0.0, 0.25),
            )
            samples.append((features, int(boundary)))
        self.fit(samples)

    def fit(self, samples: Iterable[tuple[tuple[float, ...], int]]) -> None:
        rows = [(tuple(features), int(label)) for features, label in samples]
        if not rows:
            return
        with self._lock:
            self._rows.extend(rows)
            if len(self._rows) > self.MAX_TRAINING_ROWS:
                # Keep the deterministic bootstrap prior and the most recent
                # observed examples. This prevents a long-running server from
                # growing its training set without bound.
                self._rows = self._rows[:480] + self._rows[-(self.MAX_TRAINING_ROWS - 480) :]
            self.examples += len(rows)
            try:
                import numpy as np
                from xgboost import XGBClassifier

                matrix = np.asarray([features for features, _label in self._rows], dtype=np.float32)
                labels = np.asarray([label for _features, label in self._rows], dtype=np.int32)
                positives = max(1, int(labels.sum()))
                negatives = max(1, int(len(labels) - positives))
                sample_weights = np.where(labels == 1, negatives / positives, 1.0).astype(
                    np.float32
                )
                self._model = XGBClassifier(
                    n_estimators=48,
                    max_depth=3,
                    learning_rate=0.08,
                    min_child_weight=2,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    reg_lambda=2.0,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    n_jobs=1,
                    random_state=20260802,
                    verbosity=0,
                )
                self._model.fit(matrix, labels, sample_weight=sample_weights, verbose=False)
            except Exception:
                # The dependency is part of the backend, but a damaged optional
                # environment must degrade to the deterministic DP rather than
                # make TTML rendering fail.
                self._model = None

    def probability(self, features: Sequence[float]) -> float:
        with self._lock:
            if self._model is None:
                return 0.5
            try:
                import numpy as np

                row = np.asarray([tuple(features)], dtype=np.float32)
                return float(self._model.predict_proba(row)[0, 1])
            except Exception:
                return 0.5


_MODEL: XGBoostBoundaryModel | None = None
_MODEL_LOCK = threading.Lock()


def _model() -> XGBoostBoundaryModel:
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                _MODEL = XGBoostBoundaryModel()
    return _MODEL


def learned_boundary_score(
    word_timings: Sequence[dict], break_index: int, gap_ms: float = 700.0
) -> float:
    """Return a centered learned score in approximately ``[-1.5, 1.5]``."""
    probability = _model().probability(boundary_features(word_timings, break_index, gap_ms))
    return 3.0 * (probability - 0.5)


def observe_source_lines(
    word_timings: Sequence[dict], lines: Sequence[Sequence[dict]], gap_ms: float = 700.0
) -> None:
    """Adapt the model from source lines already supplied by the user/provider."""
    if len(word_timings) < 2 or not lines:
        return
    boundaries: set[int] = set()
    cursor = 0
    for line in lines[:-1]:
        cursor += len(line)
        if 0 < cursor < len(word_timings):
            boundaries.add(cursor)
    samples = [
        (boundary_features(word_timings, index, gap_ms), int(index in boundaries))
        for index in range(1, len(word_timings))
    ]
    _model().fit(samples)


def learned_example_count() -> int:
    """Expose training count for diagnostics and tests."""
    return _model().examples
