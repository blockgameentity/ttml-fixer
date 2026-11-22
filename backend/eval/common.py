"""Shared helpers for the alignment evaluation harness.

The harness answers one question: how far, in milliseconds, is each predicted
word start from where the word actually begins? Everything else is derived
from that.
"""

from __future__ import annotations

import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent
ROOT = BACKEND.parent
EVAL_DIR = BACKEND / "eval"
CACHE_DIR = EVAL_DIR / ".cache"
RESULTS = EVAL_DIR / "results.jsonl"

SR = 16000

REAL_AUDIO = EVAL_DIR / "real_song" / "her favorite band - Boy Toy.mp3"
REAL_LYRICS = EVAL_DIR / "real_song" / "lyrics.txt"

sys.path.insert(0, str(BACKEND / "src"))


# -- espeak-ng -------------------------------------------------------------

#: espeak-ng may be installed system-wide or unpacked into the user's prefix
#: (the harness must run without root).
_LOCAL_ESPEAK = Path.home() / ".local" / "opt" / "espeak"


def espeak_binary() -> str | None:
    """Locate an espeak-ng binary, system or user-local."""
    found = shutil.which("espeak-ng") or shutil.which("espeak")
    if found:
        return found
    local = _LOCAL_ESPEAK / "usr" / "bin" / "espeak-ng"
    return str(local) if local.exists() else None


def espeak_env() -> dict:
    env = dict(os.environ)
    lib = _LOCAL_ESPEAK / "usr" / "lib"
    if lib.exists():
        env["LD_LIBRARY_PATH"] = f"{lib}:{env.get('LD_LIBRARY_PATH', '')}"
        env["ESPEAK_DATA_PATH"] = str(_LOCAL_ESPEAK / "usr" / "share")
    return env


def say(text: str, *, speed: int = 150, pitch: int = 50, voice: str = "en-us") -> np.ndarray:
    """Render ``text`` to a mono 16 kHz float32 waveform with espeak-ng."""
    binary = espeak_binary()
    if binary is None:
        raise RuntimeError("espeak-ng not found; cannot build the synthetic bench")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "out.wav"
        subprocess.run(
            [binary, "-v", voice, "-s", str(speed), "-p", str(pitch),
             "-w", str(wav), text],
            check=True, env=espeak_env(),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return read_wav(wav)


# -- audio io --------------------------------------------------------------


def read_wav(path: Path | str, sr: int = SR) -> np.ndarray:
    """Decode any audio file to mono float32 at ``sr`` using ffmpeg."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", str(path), "-f", "f32le",
         "-ac", "1", "-ar", str(sr), "-"],
        check=True, stdout=subprocess.PIPE,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def write_wav(path: Path, audio: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio, -1.0, 1.0).astype(np.float32)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "quiet", "-f", "f32le", "-ac", "1",
         "-ar", str(sr), "-i", "-", str(path)],
        check=True, input=pcm.tobytes(),
    )


def trim_silence(audio: np.ndarray, *, threshold: float = 0.02,
                 pad_ms: int = 5, sr: int = SR) -> np.ndarray:
    """Trim leading/trailing near-silence so a clip starts at its onset.

    Ground truth depends on this: a word clip must begin where the word is
    audible, not where the synthesiser's padding begins.
    """
    if audio.size == 0:
        return audio
    peak = float(np.abs(audio).max())
    if peak <= 0:
        return audio
    loud = np.abs(audio) > threshold * peak
    if not loud.any():
        return audio
    pad = int(pad_ms * sr / 1000)
    first = max(0, int(np.argmax(loud)) - pad)
    last = min(len(audio), len(audio) - int(np.argmax(loud[::-1])) + pad)
    return audio[first:last]


# -- metrics ---------------------------------------------------------------


@dataclass
class CaseScore:
    """Per-case alignment error against exact ground truth."""

    name: str
    words: int
    mean_ms: float
    median_ms: float
    p90_ms: float
    within_100: float
    within_200: float
    within_300: float
    catastrophic: int  # words more than 1s off
    end_median_ms: float
    worst: list[tuple[str, int]] = field(default_factory=list)

    def row(self) -> dict:
        d = dict(self.__dict__)
        d["worst"] = [list(w) for w in self.worst]
        return d


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))
    return float(ordered[idx])


def score_case(name: str, predicted: list[dict], truth: list[dict]) -> CaseScore:
    """Compare predicted word timings against ground-truth word timings.

    Both lists must be word-for-word aligned (same length, same order), which
    the bench guarantees by construction.
    """
    if len(predicted) != len(truth):
        raise ValueError(
            f"{name}: predicted {len(predicted)} words, truth has {len(truth)}"
        )
    start_err = [abs(p["start_ms"] - t["start_ms"]) for p, t in zip(predicted, truth)]
    end_err = [abs(p["end_ms"] - t["end_ms"]) for p, t in zip(predicted, truth)]
    n = len(start_err) or 1
    worst = sorted(
        ((t["word"], int(e)) for t, e in zip(truth, start_err)),
        key=lambda x: -x[1],
    )[:5]
    return CaseScore(
        name=name,
        words=len(truth),
        mean_ms=round(statistics.fmean(start_err), 1),
        median_ms=round(statistics.median(start_err), 1),
        p90_ms=round(percentile(start_err, 0.9), 1),
        within_100=round(100 * sum(e <= 100 for e in start_err) / n, 1),
        within_200=round(100 * sum(e <= 200 for e in start_err) / n, 1),
        within_300=round(100 * sum(e <= 300 for e in start_err) / n, 1),
        catastrophic=sum(e > 1000 for e in start_err),
        end_median_ms=round(statistics.median(end_err), 1),
        worst=worst,
    )


def mix_at_snr(vocal: np.ndarray, backing: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix ``vocal`` over ``backing`` at a target signal-to-noise ratio."""
    if backing.size < vocal.size:
        reps = int(np.ceil(vocal.size / max(1, backing.size)))
        backing = np.tile(backing, reps)
    backing = backing[: vocal.size]
    v_rms = float(np.sqrt(np.mean(vocal**2))) or 1e-9
    b_rms = float(np.sqrt(np.mean(backing**2))) or 1e-9
    target_b = v_rms / (10 ** (snr_db / 20))
    mixed = vocal + backing * (target_b / b_rms)
    peak = float(np.abs(mixed).max()) or 1.0
    return (mixed / peak * 0.95).astype(np.float32)
