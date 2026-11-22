"""End-to-end run against the real song and lyrics in the repo root.

Exercises the mode the user actually cares about: an mp3 plus plain,
unsynchronized lyrics, producing word-level TTML. Uses the real models
(no mocks) so the whole stack is validated.

Run with:  uv run python test_real_song.py
"""

from __future__ import annotations

import asyncio
import pathlib
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0, "src")

ROOT = pathlib.Path(__file__).resolve().parent.parent
AUDIO = ROOT / "her favorite band - Boy Toy.mp3"
LYRICS = ROOT / "lyrics.txt"

TTML_NS = "http://www.w3.org/ns/ttml"


def fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def ok(msg: str) -> None:
    print(f"  [PASS] {msg}")


async def main() -> int:
    print("=" * 64)
    print("Real end-to-end run: mp3 + plain lyrics -> word-level TTML")
    print("=" * 64)

    if not AUDIO.exists():
        fail(f"missing audio: {AUDIO}")
        return 1
    if not LYRICS.exists():
        fail(f"missing lyrics: {LYRICS}")
        return 1

    lyrics = LYRICS.read_text(encoding="utf-8").strip()
    audio_bytes = AUDIO.read_bytes()
    expected_words = len(lyrics.split())
    print(f"\naudio : {AUDIO.name} ({len(audio_bytes)/1e6:.2f} MB)")
    print(f"lyrics: {expected_words} words, {len(lyrics.splitlines())} lines")

    from ttml_fixer.services import gpu_guard
    from ttml_fixer.services.pipeline import process_audio

    print(f"\nfree VRAM before: {gpu_guard.free_vram_mib()} MiB")

    t0 = time.time()
    result = await process_audio(audio_bytes, lyrics=lyrics)
    elapsed = time.time() - t0

    print(f"elapsed: {elapsed:.1f}s")
    print(f"free VRAM after : {gpu_guard.free_vram_mib()} MiB")
    print(f"status: {result.status}")
    if result.error:
        print(f"error : {result.error}")

    failures = 0

    # --- status -----------------------------------------------------------
    if str(result.status).endswith("COMPLETED") or result.status == "completed":
        ok("job completed")
    else:
        fail(f"job status is {result.status}")
        failures += 1

    # --- no silent degradation -------------------------------------------
    degraded = getattr(result, "degraded", []) or []
    if not degraded:
        ok("no stage fell back to a heuristic")
    else:
        fail(f"stages degraded to heuristics: {', '.join(degraded)}")
        failures += 1

    # --- word timings -----------------------------------------------------
    words = result.words or []
    print(f"\nwords produced: {len(words)} (lyrics had {expected_words})")
    if words:
        ok("word timings produced")
    else:
        fail("no word timings")
        failures += 1

    if len(words) == expected_words:
        ok("every lyric word got a timing")
    else:
        fail(f"word count mismatch: {len(words)} vs {expected_words}")
        failures += 1

    # Timings must be ordered, non-negative and non-inverted.
    bad_order = bad_range = 0
    prev_end = -1
    for w in words:
        if w.start_ms < 0 or w.end_ms < 0 or w.end_ms < w.start_ms:
            bad_range += 1
        if w.start_ms < prev_end - 1:
            bad_order += 1
        prev_end = w.end_ms
    if bad_range == 0:
        ok("all timings non-negative and end >= start")
    else:
        fail(f"{bad_range} words have invalid ranges")
        failures += 1
    if bad_order == 0:
        ok("timings are monotonically ordered")
    else:
        fail(f"{bad_order} words go backwards in time")
        failures += 1

    # Timings must not all be identical (a real alignment spreads them out).
    if words:
        span = words[-1].end_ms - words[0].start_ms
        print(f"timing span: {span/1000:.1f}s")
        if span > 1000:
            ok("timings span a plausible duration")
        else:
            fail(f"timings collapsed into {span}ms")
            failures += 1

    # The bug this catches: an even-distribution fallback gives every word an
    # almost identical duration. Real forced alignment produces varied
    # durations, because "a" is not as long as "everything".
    if len(words) > 20:
        durations = [w.end_ms - w.start_ms for w in words]
        distinct = len(set(durations))
        spread = max(durations) - min(durations)
        print(f"word durations: {distinct} distinct, spread {spread}ms")
        if distinct > 5 and spread > 100:
            ok("durations vary, consistent with real forced alignment")
        else:
            fail(
                f"durations are near-uniform ({distinct} distinct, {spread}ms "
                "spread): these look evenly distributed, not aligned"
            )
            failures += 1

        # Real lyrics rarely start at t=0; there is usually an intro.
        print(f"first word starts at {words[0].start_ms}ms")

    # --- TTML -------------------------------------------------------------
    ttml = result.ttml_content or ""
    print(f"\nTTML length: {len(ttml)} chars")
    if not ttml:
        fail("no TTML produced")
        return failures + 1

    try:
        root = ET.fromstring(ttml)
        ok("TTML parses as valid XML")
    except ET.ParseError as e:
        fail(f"TTML is not well-formed XML: {e}")
        (ROOT / "out.debug.ttml").write_text(ttml, encoding="utf-8")
        return failures + 1

    if root.tag == f"{{{TTML_NS}}}tt":
        ok("root element is a TTML <tt>")
    else:
        fail(f"unexpected root element {root.tag}")
        failures += 1

    spans = root.findall(f".//{{{TTML_NS}}}span")
    print(f"TTML spans: {len(spans)}")
    if len(spans) == len(words):
        ok("one <span> per word")
    else:
        fail(f"span count {len(spans)} != word count {len(words)}")
        failures += 1

    # Lyric lines: one <p> per line is what a karaoke player renders.
    paras = root.findall(f".//{{{TTML_NS}}}p")
    print(f"TTML lines (<p>): {len(paras)}")
    if len(paras) > 1:
        ok("lyrics are split into multiple lines")
    else:
        fail("all lyrics landed in a single <p>")
        failures += 1

    # A uniform words-per-line count means the LLM never ran and a naive
    # chunker filled in. Real lyric lines vary in length.
    if len(paras) > 3:
        per_line = [len(p.findall(f"{{{TTML_NS}}}span")) for p in paras]
        distinct_lines = len(set(per_line))
        print(f"words per line: {per_line[:12]}{' ...' if len(per_line) > 12 else ''}")
        if distinct_lines > 1:
            ok("line lengths vary, consistent with real phrase grouping")
        else:
            fail(
                f"every line has exactly {per_line[0]} words: this is naive "
                "chunking, not phrase-aware grouping"
            )
            failures += 1

    timed = [s for s in spans if s.get("begin") and s.get("end")]
    if len(timed) == len(spans) and spans:
        ok("every span carries begin/end timing")
    else:
        fail(f"{len(spans) - len(timed)} spans missing timing attributes")
        failures += 1

    out = ROOT / "out.ttml"
    out.write_text(ttml, encoding="utf-8")
    print(f"\nwrote {out}")
    print("\n--- first 400 chars ---")
    print(ttml[:400])

    print("\n" + "=" * 64)
    if failures:
        print(f"FAILED: {failures} check(s)")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
