"""Synthetic alignment benchmark with exact, sample-accurate ground truth.

Forced alignment cannot be improved without measuring it, and measuring it
needs word boundaries that are known rather than guessed. This module builds
them: every word is rendered as its own espeak-ng clip, trimmed to its onset,
and concatenated with scripted silences. The true start and end of each word is
therefore known exactly, with no human labelling.

The cases deliberately span the failure modes that matter for song lyrics:

============  ==========================================================
case          what it stresses
============  ==========================================================
dry           clean speech, the easy baseline
snr10/5/0     the same words buried in the repo's real backing track,
              which is what the aligner actually faces in a song
sung          slower and pitch-shifted, imitating sustained singing
chorus        a repeated chorus, where an aligner can lock onto the
              wrong repetition and shift a whole section
long_gaps     instrumental breaks between lines, where an aligner tends
              to smear words across the silence
============  ==========================================================
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common import (
    CACHE_DIR,
    REAL_AUDIO,
    SR,
    mix_at_snr,
    read_wav,
    say,
    trim_silence,
    write_wav,
)

VERSE = [
    "kiss me scratch me a million times",
    "punch me spit on me until i cry",
    "hurt me leave bite marks on my side",
    "i am a boy toy for you until i die",
]

CHORUS = [
    "bite on my tattoos",
    "do not leave until the morning",
    "tell me how bad you want it",
]


@dataclass
class SynthCase:
    """One synthetic song: audio plus the exact timing of every word."""

    name: str
    audio: np.ndarray
    truth: list[dict]

    @property
    def transcript(self) -> str:
        return " ".join(w["word"] for w in self.truth)

    @property
    def lyrics(self) -> str:
        """Transcript with the original line breaks, for the formatter."""
        lines: list[list[str]] = []
        current = -1
        for w in self.truth:
            if w["line"] != current:
                current = w["line"]
                lines.append([])
            lines[-1].append(w["word"])
        return "\n".join(" ".join(line) for line in lines)


def _build_track(
    lines: list[str],
    *,
    speed: int = 150,
    pitch: int = 50,
    word_gap_ms: int = 60,
    line_gap_ms: int = 500,
    lead_in_ms: int = 1200,
) -> tuple[np.ndarray, list[dict]]:
    """Concatenate per-word clips, recording each word's exact position."""
    chunks: list[np.ndarray] = [np.zeros(int(lead_in_ms * SR / 1000), np.float32)]
    cursor = lead_in_ms
    truth: list[dict] = []

    for line_no, line in enumerate(lines):
        for word in line.split():
            clip = trim_silence(say(word, speed=speed, pitch=pitch))
            duration_ms = int(round(len(clip) * 1000 / SR))
            truth.append(
                {
                    "word": word,
                    "start_ms": cursor,
                    "end_ms": cursor + duration_ms,
                    "line": line_no,
                }
            )
            chunks.append(clip)
            cursor += duration_ms
            gap = np.zeros(int(word_gap_ms * SR / 1000), np.float32)
            chunks.append(gap)
            cursor += word_gap_ms
        extra = line_gap_ms - word_gap_ms
        if extra > 0:
            chunks.append(np.zeros(int(extra * SR / 1000), np.float32))
            cursor += extra

    audio = np.concatenate(chunks).astype(np.float32)
    peak = float(np.abs(audio).max()) or 1.0
    return (audio / peak * 0.9).astype(np.float32), truth


def _backing() -> np.ndarray:
    """Real instrumental-ish audio to mix under the synthetic vocal.

    Using the repo's own song is deliberate: the interference the aligner has
    to survive should look like the interference it meets in production.
    """
    if not REAL_AUDIO.exists():
        rng = np.random.default_rng(0)
        return rng.standard_normal(SR * 60).astype(np.float32) * 0.1
    return read_wav(REAL_AUDIO)


def build_cases(names: list[str] | None = None) -> list[SynthCase]:
    """Build (and disk-cache) the benchmark cases.

    Caching matters for the feedback loop: the bench must be byte-identical
    across runs, or two runs are not comparable.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    wanted = set(names or ALL_CASES)
    cases: list[SynthCase] = []

    for name in ALL_CASES:
        if name not in wanted:
            continue
        wav = CACHE_DIR / f"{name}.wav"
        meta = CACHE_DIR / f"{name}.json"
        if wav.exists() and meta.exists():
            cases.append(
                SynthCase(name, read_wav(wav), json.loads(meta.read_text()))
            )
            continue

        audio, truth = _make(name)
        write_wav(wav, audio)
        meta.write_text(json.dumps(truth))
        # Re-read so the cached and freshly built cases are bit-identical.
        cases.append(SynthCase(name, read_wav(wav), truth))

    return cases


def _make(name: str) -> tuple[np.ndarray, list[dict]]:
    if name == "dry":
        return _build_track(VERSE)
    if name.startswith("snr"):
        audio, truth = _build_track(VERSE)
        return mix_at_snr(audio, _backing(), float(name[3:])), truth
    if name == "sung":
        # Slow, low-pitched delivery with long held words, mixed with music:
        # the closest cheap approximation of singing.
        audio, truth = _build_track(VERSE, speed=95, pitch=30, word_gap_ms=120)
        return mix_at_snr(audio, _backing(), 8.0), truth
    if name == "chorus":
        audio, truth = _build_track(CHORUS * 3, line_gap_ms=700)
        return mix_at_snr(audio, _backing(), 8.0), truth
    if name == "long_gaps":
        audio, truth = _build_track(VERSE, line_gap_ms=4000)
        return mix_at_snr(audio, _backing(), 8.0), truth
    raise ValueError(f"unknown case {name}")


ALL_CASES = ["dry", "snr10", "snr5", "snr0", "sung", "chorus", "long_gaps"]


if __name__ == "__main__":
    for case in build_cases():
        seconds = len(case.audio) / SR
        print(f"{case.name:10s} {seconds:6.1f}s  {len(case.truth):3d} words")
