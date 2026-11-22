"""Run the alignment benchmark and record one comparable row per run.

Usage::

    uv run python eval/run.py --tag baseline
    uv run python eval/run.py --tag with-separation

Prints a single scalar SCORE (median absolute word-start error in ms, lower is
better) and appends the full metric set to ``eval/results.jsonl`` so successive
runs can be compared mechanically rather than by impression.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import torch

from common import RESULTS, SR, score_case
from synth_bench import ALL_CASES, build_cases


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def peak_vram_mib() -> int:
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.max_memory_allocated() / 1024 / 1024)


def relevant_env() -> dict:
    """Config knobs that change alignment, recorded so a row is reproducible."""
    import os

    keys = [
        "TTML_FIXER_SEPARATE_VOCALS",
        "TTML_FIXER_CHUNK_ALIGN",
        "TTML_FIXER_CROSS_ALIGN",
        "TTML_FIXER_SNAP_ONSETS",
    ]
    return {k: os.environ.get(k, "") for k in keys}


def align_case(case, aligner) -> list[dict]:
    waveform = torch.from_numpy(np.asarray(case.audio, dtype=np.float32))
    return aligner.align(waveform, case.transcript, SR)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, help="Name for this run")
    parser.add_argument("--cases", nargs="*", default=ALL_CASES)
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    from ttml_fixer.services.aligner import get_aligner

    cases = build_cases(args.cases)
    aligner = get_aligner()

    started = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    scores = []
    for case in cases:
        t0 = time.time()
        predicted = align_case(case, aligner)
        score = score_case(case.name, predicted, case.truth)
        scores.append(score)
        print(
            f"{case.name:10s} median {score.median_ms:7.1f}ms  "
            f"p90 {score.p90_ms:7.1f}ms  "
            f"<=200ms {score.within_200:5.1f}%  "
            f"bad {score.catastrophic:2d}  ({time.time()-t0:.1f}s)"
        )
        if score.median_ms > 150:
            print(f"           worst: {score.worst}")

    elapsed = time.time() - started
    medians = [s.median_ms for s in scores]
    overall = round(float(np.median(medians)), 1)
    within200 = round(float(np.mean([s.within_200 for s in scores])), 1)
    p90 = round(float(np.mean([s.p90_ms for s in scores])), 1)
    catastrophic = sum(s.catastrophic for s in scores)

    print("-" * 62)
    print(
        f"SCORE {overall}ms (median of case medians)   "
        f"p90 {p90}ms   <=200ms {within200}%   catastrophic {catastrophic}"
    )
    print(f"elapsed {elapsed:.1f}s   peak VRAM {peak_vram_mib()} MiB")

    if not args.no_log:
        row = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tag": args.tag,
            "git_sha": git_sha(),
            "env": relevant_env(),
            "score_ms": overall,
            "p90_ms": p90,
            "within_200_pct": within200,
            "catastrophic": catastrophic,
            "elapsed_s": round(elapsed, 1),
            "peak_vram_mib": peak_vram_mib(),
            "cases": [s.row() for s in scores],
        }
        with RESULTS.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"logged to {RESULTS}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
