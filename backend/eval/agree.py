"""Guardrail metrics for the real song, where no ground truth exists.

The synthetic bench measures error exactly, but its "singing" is a speech
synthesiser, so it cannot judge anything that depends on real vocals, source
separation above all. These two label-free metrics fill that gap:

agreement
    Two aligners built on different architectures, trained on different data,
    fail in different places. When they agree, both are probably right; when
    they diverge, at least one is wrong. Median disagreement is therefore a
    usable proxy for error, and it cannot be gamed by tuning against espeak.

vocal occupancy
    A word placed where nobody is singing is wrong regardless of what any model
    says. Measuring each span against the energy envelope of the separated
    vocal stem catches whole sections drifting into instrumental breaks.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys

import numpy as np
import torch

from common import REAL_AUDIO, REAL_LYRICS, SR, read_wav


def load_real() -> tuple[torch.Tensor, str]:
    audio = read_wav(REAL_AUDIO)
    lyrics = REAL_LYRICS.read_text(encoding="utf-8").strip()
    return torch.from_numpy(np.asarray(audio, dtype=np.float32)), lyrics


def vocal_envelope(waveform: torch.Tensor, *, frame_ms: int = 20) -> np.ndarray:
    """RMS energy per frame of the separated vocal stem, normalised to [0, 1]."""
    from ttml_fixer.services.separator import get_separator

    vocals = get_separator().separate(waveform, SR).numpy()
    get_separator().unload()

    hop = int(SR * frame_ms / 1000)
    usable = len(vocals) // hop * hop
    frames = vocals[:usable].reshape(-1, hop)
    rms = np.sqrt((frames**2).mean(axis=1))
    return rms / (rms.max() or 1.0)


def occupancy(timings: list[dict], envelope: np.ndarray, *,
              frame_ms: int = 20, floor: float = 0.05) -> dict:
    """How much of each word's span actually contains vocal energy."""
    voiced = envelope > floor
    covered = 0
    silent_spans = 0
    for t in timings:
        a = min(len(voiced) - 1, max(0, t["start_ms"] // frame_ms))
        b = min(len(voiced), max(a + 1, t["end_ms"] // frame_ms))
        window = voiced[a:b]
        if window.any():
            covered += 1
        else:
            silent_spans += 1
    total = len(timings) or 1
    return {
        "voiced_pct": round(100 * covered / total, 1),
        "silent_spans": silent_spans,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold-ms", type=int, default=500)
    args = parser.parse_args()

    from ttml_fixer.services import ctc_aligner as ctc_mod
    from ttml_fixer.services.aligner import get_aligner

    waveform, lyrics = load_real()
    words = lyrics.split()

    # Compare the two aligners as they are actually configured, but without
    # fusion, so the two opinions stay independent.
    os.environ["TTML_FIXER_CROSS_ALIGN"] = "false"
    primary = get_aligner().align(waveform, lyrics, SR)
    secondary = ctc_mod.get_ctc_aligner().align(
        get_aligner()._isolate_vocals(waveform, SR), words, SR
    )
    ctc_mod.get_ctc_aligner().unload()

    deltas = [abs(a["start_ms"] - b["start_ms"]) for a, b in zip(primary, secondary)]
    bad = ctc_mod.disagreements(primary, secondary, args.threshold_ms)

    separated = os.environ.get("TTML_FIXER_SEPARATE_VOCALS", "true")
    print(f"separation={separated}  words={len(words)}")
    print(f"median disagreement : {statistics.median(deltas):.0f} ms")
    print(f"mean   disagreement : {statistics.fmean(deltas):.0f} ms")
    print(f"words over {args.threshold_ms}ms apart : {len(bad)} "
          f"({100*len(bad)/max(1,len(words)):.1f}%)")
    if bad:
        print("  " + ", ".join(f"{w}(+{d})" for _, w, d in bad[:12]))

    envelope = vocal_envelope(waveform)
    fused = ctc_mod.fuse(primary, secondary)
    for label, timings in (("primary", primary), ("ctc", secondary), ("fused", fused)):
        stats = occupancy(timings, envelope)
        print(f"{label:8s} voiced {stats['voiced_pct']:5.1f}%   "
              f"silent spans {stats['silent_spans']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
