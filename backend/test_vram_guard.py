"""Verify the VRAM guard keeps the display server alive under memory pressure.

Regression test for the desktop logouts of 2026-07-26, where the wayfire
compositor died three times because the backend consumed all VRAM and the
NVIDIA display driver could no longer allocate scanout buffers::

    [drm:nv_drm_gem_alloc_nvkms_memory_ioctl] *ERROR* Failed to allocate
    NVKMS memory for GEM object

Run with:  .venv/bin/python test_vram_guard.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ttml_fixer.services import gpu_guard as guard

MIB = 1024 * 1024


failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}{f'  ({detail})' if detail else ''}")
    if not condition:
        failures.append(name)


def nvidia_free_mib() -> int | None:
    """Free VRAM per the driver, independent of torch's own accounting."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0:
            return int(out.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return None


def test_state_space() -> None:
    """The reserve must survive every plausible GPU size, including tiny ones."""
    print("\n[1] State space: fraction is sane across GPU sizes")
    reserve = guard.compositor_reserve_mib()
    # Spans integrated laptop GPUs through datacenter cards.
    for total in (512, 1024, 2048, 3072, 4096, 6144, 8192, 11264,
                  12288, 16384, 24564, 32768, 49152, 81920):
        frac = guard.compute_memory_fraction(total)
        usable = int(total * frac)
        free = total - usable
        check(
            f"total={total} MiB -> frac={frac:.4f}, free={free} MiB",
            0.0 < frac < 1.0 and free >= 1 and usable >= 1,
        )
        # On any card with room for the full reserve, it must be honoured.
        if total - reserve >= guard.MIN_USABLE_VRAM_MIB:
            check(
                f"  reserve honoured at {total} MiB",
                free >= reserve - 1,
                f"free={free} >= reserve={reserve}",
            )


def test_invalid_input() -> None:
    print("\n[2] Invalid input is rejected")
    for bad in (0, -1, -4096):
        try:
            guard.compute_memory_fraction(bad)
            check(f"total_mib={bad} raises", False)
        except ValueError:
            check(f"total_mib={bad} raises ValueError", True)


def test_custom_reserve() -> None:
    print("\n[3] Explicit reserve is respected")
    for reserve in (0, 512, 1024, 4096, 8192):
        frac = guard.compute_memory_fraction(24564, reserve_mib=reserve)
        free = 24564 - int(24564 * frac)
        check(
            f"reserve={reserve} MiB -> free={free} MiB",
            free >= min(reserve, 24564) - 1 and 0.0 < frac < 1.0,
        )


def test_live_cap() -> None:
    """The real payoff: exhausting VRAM must OOM Python, not kill the desktop."""
    print("\n[4] Live GPU: allocator cap holds under pressure")
    try:
        import torch
    except ImportError:
        print("  [SKIP] torch unavailable")
        return
    if not torch.cuda.is_available():
        print("  [SKIP] no CUDA device")
        return

    total_mib = torch.cuda.get_device_properties(0).total_memory // MIB
    reserve = guard.compositor_reserve_mib()
    applied = guard.apply(force=True)
    check("guard applied", applied is not None, f"fraction={applied}")

    baseline_free = nvidia_free_mib()
    print(f"  total={total_mib} MiB, reserve={reserve} MiB, free={baseline_free} MiB")

    # Allocate 256 MiB blocks until the guard stops us.
    blocks = []
    oom = False
    min_free = baseline_free if baseline_free is not None else total_mib
    try:
        for _ in range(total_mib // 256 + 8):
            blocks.append(torch.empty(256 * MIB // 2, dtype=torch.float16, device="cuda"))
            free_now = nvidia_free_mib()
            if free_now is not None:
                min_free = min(min_free, free_now)
    except torch.cuda.OutOfMemoryError:
        oom = True
    except RuntimeError as e:
        oom = "out of memory" in str(e).lower()
        if not oom:
            raise

    allocated_mib = len(blocks) * 256
    print(f"  allocated {allocated_mib} MiB before stopping; min free = {min_free} MiB")

    check(
        "hit a recoverable CUDA OOM instead of exhausting the card",
        oom,
        f"allocated {allocated_mib} MiB",
    )
    # The whole point: the display server always had VRAM to allocate from.
    # This is the assertion that maps directly to the compositor crash, so it
    # is strict: free VRAM must never dip below the reserve.
    check(
        "display reserve never encroached",
        min_free is None or min_free >= reserve,
        f"min free {min_free} MiB vs reserve {reserve} MiB",
    )

    del blocks
    guard.release()
    after = nvidia_free_mib()
    check(
        "VRAM returned to driver after release()",
        after is None or baseline_free is None or after >= baseline_free * 0.9,
        f"free {after} MiB (baseline {baseline_free} MiB)",
    )


def test_no_device_map_auto() -> None:
    """device_map='auto' ignores the per-process cap; it must stay gone.

    Only actual code counts: prose in docstrings and comments explaining *why*
    it was removed must not trip the check.
    """
    print("\n[5] No service uses device_map='auto' in code")
    import io
    import pathlib
    import tokenize

    needles = ('device_map"] = "auto"', "device_map='auto'", 'device_map="auto"')

    for path in sorted(pathlib.Path("src").rglob("*.py")):
        src = path.read_text(encoding="utf-8")
        # Strip comments and docstrings so only executable code is scanned.
        code_lines: list[str] = []
        try:
            for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                if tok.type == tokenize.COMMENT:
                    continue
                if tok.type == tokenize.STRING and tok.line.strip().startswith(
                    ('"""', "'''")
                ):
                    continue  # docstring
                code_lines.append(tok.string)
        except tokenize.TokenError:
            code_lines = [src]
        code = " ".join(code_lines)
        check(
            f"{path} free of device_map='auto'",
            not any(n in code for n in needles),
        )


def test_services_unload() -> None:
    """Every model service must be able to hand its VRAM back."""
    print("\n[6] All model services release VRAM")
    import pathlib

    for name in ("transcriber", "aligner"):
        text = pathlib.Path(f"src/ttml_fixer/services/{name}.py").read_text()
        check(f"{name}.unload() defined", "def unload(self)" in text)
        check(f"{name} applies guard", "gpu_guard.apply()" in text)


def main() -> int:
    print("=" * 62)
    print("VRAM guard regression tests (compositor-crash prevention)")
    print("=" * 62)
    test_state_space()
    test_invalid_input()
    test_custom_reserve()
    test_no_device_map_auto()
    test_services_unload()
    test_live_cap()

    print("\n" + "=" * 62)
    if failures:
        print(f"FAILED ({len(failures)}):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
