"""Regression test for word-timing accuracy on the real song.

Accuracy is easy to break silently: a model swap, a threshold change, or a
reordered pipeline stage can leave every existing test passing while the
timings quietly get worse. This test pins the numbers.

It uses the splice-invariance measurement from ``eval/perturb.py``, which
yields exact per-word error on genuine singing without any hand labelling:
insert a known silence into an instrumental gap, and every word after it must
move by exactly that much.

Multiple splice points are measured so a single unlucky gap does not set the
floor, and so model nondeterminism averages out a little.

Run with:  uv run python test_accuracy.py
"""

from __future__ import annotations

import sys

sys.path.insert(0, "src")
sys.path.insert(0, "eval")

#: Floors, not targets. The pre-improvement baseline was 74.9% within 200ms
#: and 41 catastrophic. These floors sit below the measured values with enough
#: room that model nondeterminism does not trip them, but far enough above the
#: baseline that undoing any of the accuracy work fails this test.
MIN_WITHIN_200_PCT = 80.0
MAX_CATASTROPHIC_PER_SPLICE = 16

#: Number of instrumental gaps to splice into, so the score is not the luck of
#: one gap. Each must move enough words to be meaningful.
NUM_SPLICES = 3
SPLICE_MS = 1500


def main() -> int:
    from common import REAL_AUDIO, REAL_LYRICS, SR, read_wav
    from perturb import find_quiet_points, measure

    if not REAL_AUDIO.exists():
        print(f"  [SKIP] missing {REAL_AUDIO}")
        return 0

    import torch

    from ttml_fixer.services.pipeline import _align_lyrics
    from ttml_fixer.services.separator import get_separator

    audio = read_wav(REAL_AUDIO)
    lyrics = REAL_LYRICS.read_text(encoding="utf-8").strip()

    vocals = get_separator().separate(torch.from_numpy(audio), SR).numpy()
    get_separator().unload()

    points = find_quiet_points(vocals, count=NUM_SPLICES)
    if not points:
        print("  [SKIP] no instrumental gap to splice into")
        return 0

    def align(wave, text, sr):
        return _align_lyrics(wave, text, sr)[0]

    rows = []
    all_errors = []
    total_catastrophic = 0
    for point in points:
        r = measure(align, audio, lyrics, at_ms=point, duration_ms=SPLICE_MS)
        rows.append(r)
        all_errors.extend(r["errors"])
        total_catastrophic += r["catastrophic"]
        print(
            f"splice at {r['at_ms']}ms, inserted {SPLICE_MS}ms  "
            f"<=200ms {r['within_200_pct']:.1f}%  "
            f"p90 {r['p90_ms']}ms  catastrophic {r['catastrophic']}"
        )

    within_200_pct = round(
        100 * sum(e <= 200 for e in all_errors) / max(1, len(all_errors)), 1
    )
    print("-" * 62)
    print(
        f"AGGREGATE over {len(rows)} splices ({len(all_errors)} words moved)  "
        f"<=200ms {within_200_pct}%  catastrophic {total_catastrophic}"
    )

    max_catastrophic = MAX_CATASTROPHIC_PER_SPLICE * len(rows)
    failures = 0
    if within_200_pct >= MIN_WITHIN_200_PCT:
        print(f"  [PASS] at least {MIN_WITHIN_200_PCT}% of words within 200ms")
    else:
        print(
            f"  [FAIL] only {within_200_pct}% of words within 200ms, "
            f"expected at least {MIN_WITHIN_200_PCT}%"
        )
        failures += 1

    if total_catastrophic <= max_catastrophic:
        print(
            f"  [PASS] at most {max_catastrophic} words more than 1s out "
            f"({total_catastrophic} observed)"
        )
    else:
        print(
            f"  [FAIL] {total_catastrophic} words are more than 1s out, "
            f"expected at most {max_catastrophic}"
        )
        failures += 1

    print("\n" + ("FAILED" if failures else "ALL CHECKS PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
