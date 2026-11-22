"""Exact ground truth on real singing, without any human labelling.

The synthetic bench measures error exactly but its "singing" is a speech
synthesiser, so it cannot be trusted to rank changes that depend on real
vocals. This module gets exact ground truth on the real song instead, using a
perturbation that has a known correct answer.

**The idea.** Find a moment in the song where nobody is singing. Splice a known
duration of silence in at that point. Every word before the splice must keep
its original timing; every word after must shift by exactly the inserted
duration. Nothing else about the song has changed, so any deviation from that
is alignment error, measured in milliseconds, on genuine singing.

This cannot detect a constant offset applied to the whole song, but a constant
offset is not the failure mode that hurts: whole sections drifting, words
smearing across instrumental breaks, and the aligner locking onto the wrong
repetition of a chorus all show up here, and those are exactly the errors that
make a karaoke line feel wrong.
"""

from __future__ import annotations

import argparse
import statistics
import sys

import numpy as np
import torch
from common import REAL_AUDIO, REAL_LYRICS, SR, read_wav


def vocal_rms(vocals: np.ndarray, frame_ms: int = 20) -> np.ndarray:
    hop = int(SR * frame_ms / 1000)
    usable = len(vocals) // hop * hop
    frames = vocals[:usable].reshape(-1, hop)
    rms = np.sqrt((frames**2).mean(axis=1))
    return rms / (rms.max() or 1.0)


def find_quiet_points(
    vocals: np.ndarray,
    *,
    count: int = 3,
    min_gap_ms: int = 400,
    frame_ms: int = 20,
    floor: float = 0.06,
) -> list[int]:
    """Find instants, in ms, where the vocal is silent for long enough to cut.

    Splicing inside a held note would change the audio the aligner sees and
    invalidate the ground truth, so only genuine gaps qualify.
    """
    rms = vocal_rms(vocals, frame_ms)
    quiet = rms < floor
    runs: list[tuple[int, int]] = []
    start = None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * frame_ms >= min_gap_ms:
                runs.append((start * frame_ms, i * frame_ms))
            start = None
    # A run that extends to the end of the audio is still a valid gap; the
    # spliced-in silence simply sits at its midpoint, in trailing quiet.
    if start is not None and (len(quiet) - start) * frame_ms >= min_gap_ms:
        runs.append((start * frame_ms, len(quiet) * frame_ms))

    # Ignore the lead-in and the outro: a splice there moves almost no words
    # and would make the test look better than it is.
    total_ms = len(rms) * frame_ms
    runs = [r for r in runs if 0.15 * total_ms < r[0] < 0.85 * total_ms]
    if not runs:
        return []
    runs.sort(key=lambda r: -(r[1] - r[0]))
    picked = sorted(r[0] + (r[1] - r[0]) // 2 for r in runs[:count])
    return picked


def splice_silence(audio: np.ndarray, at_ms: int, duration_ms: int) -> np.ndarray:
    cut = int(at_ms * SR / 1000)
    pad = np.zeros(int(duration_ms * SR / 1000), dtype=np.float32)
    return np.concatenate([audio[:cut], pad, audio[cut:]]).astype(np.float32)


def measure(
    align,
    audio: np.ndarray,
    lyrics: str,
    *,
    at_ms: int,
    duration_ms: int,
) -> dict:
    """Align the song before and after a splice and score the difference."""
    base = align(torch.from_numpy(audio), lyrics, SR)
    shifted_audio = splice_silence(audio, at_ms, duration_ms)
    shifted = align(torch.from_numpy(shifted_audio), lyrics, SR)

    if len(base) != len(shifted):
        raise RuntimeError("word count changed across the splice")

    errors = []
    for b, s in zip(base, shifted):
        expected = b["start_ms"] + (duration_ms if b["start_ms"] >= at_ms else 0)
        errors.append(abs(s["start_ms"] - expected))

    n = len(errors) or 1
    return {
        "at_ms": at_ms,
        "median_ms": round(statistics.median(errors), 1),
        "mean_ms": round(statistics.fmean(errors), 1),
        "p90_ms": round(float(np.percentile(errors, 90)), 1),
        "within_200_pct": round(100 * sum(e <= 200 for e in errors) / n, 1),
        "catastrophic": sum(e > 1000 for e in errors),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--insert-ms", type=int, default=1500)
    parser.add_argument("--points", type=int, default=3)
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Measure the full pipeline path, including the unsung-lyrics "
        "check, rather than the aligner alone.",
    )
    args = parser.parse_args()

    from ttml_fixer.services.aligner import get_aligner
    from ttml_fixer.services.separator import get_separator

    audio = read_wav(REAL_AUDIO)
    lyrics = REAL_LYRICS.read_text(encoding="utf-8").strip()

    vocals = get_separator().separate(torch.from_numpy(audio), SR).numpy()
    get_separator().unload()

    points = find_quiet_points(vocals, count=args.points)
    if not points:
        print("no suitable silent point found; cannot run the invariance test")
        return 1
    print(f"splice points (ms): {points}   inserting {args.insert_ms}ms\n")

    aligner = None if args.pipeline else get_aligner()

    def align(wave: torch.Tensor, text: str, sr: int) -> list[dict]:
        """Align one waveform through the selected implementation."""
        if args.pipeline:
            from ttml_fixer.services.pipeline import _align_lyrics

            words: list[dict] = _align_lyrics(wave, text, sr)[0]
            return words
        assert aligner is not None
        return aligner.align(wave, text, sr)

    results = []
    for point in points:
        r = measure(align, audio, lyrics, at_ms=point, duration_ms=args.insert_ms)
        results.append(r)
        print(
            f"at {r['at_ms']:6d}ms  median {r['median_ms']:7.1f}  "
            f"p90 {r['p90_ms']:7.1f}  <=200ms {r['within_200_pct']:5.1f}%  "
            f"catastrophic {r['catastrophic']:3d}"
        )

    print("-" * 62)
    print(
        f"REAL-SONG SCORE {statistics.median(r['median_ms'] for r in results):.1f}ms   "
        f"<=200ms {statistics.fmean(r['within_200_pct'] for r in results):.1f}%   "
        f"catastrophic {sum(r['catastrophic'] for r in results)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
