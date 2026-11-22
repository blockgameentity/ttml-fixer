"""Measure the value of local line-break ranking.

The formatter never affects word timings. This script compares the feature-rich
ranker and simple pause heuristic on line-break positions, using supplied lyric
newlines as the reference when available. The learned XGBoost mode can be
selected through ``TTML_FIXER_FORMATTER_MODE=learned``.
"""

from __future__ import annotations

import asyncio
import sys

import torch

from common import REAL_AUDIO, REAL_LYRICS, SR, read_wav


def break_positions(lines: list[list[dict]]) -> set[int]:
    """Word indices at which a new line starts."""
    positions = set()
    cursor = 0
    for line in lines:
        positions.add(cursor)
        cursor += len(line)
    return positions


def score_breaks(predicted: set[int], truth: set[int]) -> dict:
    hits = len(predicted & truth)
    precision = hits / len(predicted) if predicted else 0.0
    recall = hits / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(100 * precision, 1),
        "recall": round(100 * recall, 1),
        "f1": round(100 * f1, 1),
    }


async def main() -> int:
    from ttml_fixer.services.aligner import get_aligner
    from ttml_fixer.services.formatter import (
        group_by_gaps,
        group_by_ranker,
        group_by_source_lines,
    )

    lyrics = REAL_LYRICS.read_text(encoding="utf-8").strip()
    audio = torch.from_numpy(read_wav(REAL_AUDIO))

    print("Aligning once; both configurations share these timings.\n")
    timings = get_aligner().align(audio, lyrics, SR)

    truth_lines = group_by_source_lines(timings, lyrics) or []
    truth = break_positions(truth_lines)
    print(f"LINE GROUPING, scored against the user's {len(truth)} line starts:")
    print(f"  pause heuristic (free)      {score_breaks(break_positions(group_by_gaps(timings)), truth)}")
    print(f"  compact local ranker         {score_breaks(break_positions(group_by_ranker(timings)), truth)}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
