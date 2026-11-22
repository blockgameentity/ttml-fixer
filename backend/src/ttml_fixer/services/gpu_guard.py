"""GPU memory guard: keep the desktop compositor alive while running models.

Why this module exists
----------------------
On a single-GPU workstation the same card renders the desktop *and* runs the
models. NVIDIA's KMS display path allocates its framebuffers from the same
VRAM pool as CUDA. When a CUDA process consumes essentially all free VRAM,
the display driver can no longer allocate scanout buffers and fails with::

    [drm:nv_drm_gem_alloc_nvkms_memory_ioctl [nvidia_drm]] *ERROR*
    [nvidia-drm] [GPU ID ...] Failed to allocate NVKMS memory for GEM object

The Wayland compositor then dies, every client dies with it, and the user is
dumped back at the login manager, losing unsaved work. This was observed during
earlier high-memory model loads with ``device_map="auto"``, which by design
expands to fill all available VRAM.

The fix is to never let the ML process claim the last slice of VRAM. We cap
the CUDA allocator so a reserve always remains for the display pipeline. A
CUDA OOM in Python is recoverable and only fails one request; VRAM starvation
of the compositor logs the whole desktop out.
"""

from __future__ import annotations

import logging
from typing import Optional

from ..constants import MIN_USABLE_VRAM_MIB, vram_guard_disabled
from ..constants import compositor_reserve_mib as _compositor_reserve_mib

logger = logging.getLogger(__name__)

MIB = 1024 * 1024

_applied = False


def compositor_reserve_mib() -> int:
    """MiB of VRAM to leave free for the display stack."""
    return _compositor_reserve_mib()


def compute_memory_fraction(
    total_mib: int,
    reserve_mib: Optional[int] = None,
) -> float:
    """Fraction of total VRAM this process may use.

    Always returns a value in ``(0.0, 1.0)`` so the reserve is never fully
    consumed, even on small cards where the reserve would otherwise exceed
    total VRAM.

    Args:
        total_mib: Total VRAM on the device, in MiB.
        reserve_mib: MiB to withhold. Defaults to :func:`compositor_reserve_mib`.

    Returns:
        Fraction in the open interval (0, 1).

    Raises:
        ValueError: If ``total_mib`` is not positive.
    """
    if total_mib <= 0:
        raise ValueError(f"total_mib must be positive, got {total_mib}")

    reserve = compositor_reserve_mib() if reserve_mib is None else reserve_mib
    reserve = max(0, reserve)

    usable = total_mib - reserve
    if usable < MIN_USABLE_VRAM_MIB:
        # Card too small to honour the full reserve. Fall back to a
        # proportional split so we still leave the display *something*.
        usable = max(MIN_USABLE_VRAM_MIB, int(total_mib * 0.75))
        usable = min(usable, total_mib - 1)  # keep at least 1 MiB free
        logger.warning(
            "VRAM reserve of %d MiB exceeds capacity of a %d MiB card; "
            "falling back to %d MiB usable.",
            reserve,
            total_mib,
            usable,
        )

    fraction = usable / total_mib
    # Clamp strictly inside (0, 1); a fraction of exactly 1.0 reintroduces the
    # compositor-starvation bug this module exists to prevent.
    return min(max(fraction, 1e-6), 0.999)


def apply(force: bool = False) -> Optional[float]:
    """Cap this process's VRAM usage so the compositor keeps its reserve.

    Idempotent: repeated calls are no-ops unless ``force`` is set. Safe to call
    when CUDA is unavailable, in which case it does nothing and returns None.

    Args:
        force: Re-apply even if already applied.

    Returns:
        The applied fraction, or None if CUDA is unavailable or capping failed.
    """
    global _applied
    if _applied and not force:
        return None

    if vram_guard_disabled():
        logger.warning(
            "VRAM guard disabled via TTML_FIXER_DISABLE_VRAM_GUARD. "
            "A CUDA OOM may now crash the desktop session."
        )
        _applied = True
        return None

    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dep in practice
        return None

    if not torch.cuda.is_available():
        return None

    try:
        total_mib = torch.cuda.get_device_properties(0).total_memory // MIB
        reserve = compositor_reserve_mib()

        # set_per_process_memory_fraction is a fraction of *total* VRAM, but the
        # compositor, browsers and other GPU clients are already holding some of
        # that total. Budgeting against total alone would let this process take
        # `total - reserve` on top of their usage and still squeeze the display
        # below the reserve. So budget against what is actually free right now.
        fraction = compute_memory_fraction(total_mib, reserve_mib=reserve)
        try:
            free_bytes, _ = torch.cuda.mem_get_info()
            free_mib = free_bytes // MIB
            in_use_by_others = max(0, total_mib - free_mib)
            if in_use_by_others:
                headroom = free_mib - reserve
                if headroom >= MIN_USABLE_VRAM_MIB:
                    fraction = min(fraction, headroom / total_mib)
                    logger.debug(
                        "Tightened cap for %d MiB already in use by other "
                        "GPU clients.",
                        in_use_by_others,
                    )
                else:
                    logger.warning(
                        "Only %d MiB VRAM free with a %d MiB reserve; other GPU "
                        "clients are using %d MiB. Model loads may OOM.",
                        free_mib,
                        reserve,
                        in_use_by_others,
                    )
        except Exception:
            # mem_get_info is unavailable on some builds; the total-based
            # fraction is still a meaningful bound.
            pass

        fraction = min(max(fraction, 1e-6), 0.999)
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        _applied = True
        logger.info(
            "VRAM guard: capped process at %.1f%% of %d MiB total "
            "(~%d MiB budget; %d MiB reserved for the display server).",
            fraction * 100,
            total_mib,
            int(total_mib * fraction),
            reserve,
        )
        return fraction
    except Exception as e:
        logger.error("Failed to apply VRAM guard: %s", e)
        return None


def release() -> None:
    """Return cached VRAM to the driver.

    Call between pipeline stages so a finished model's memory becomes available
    to the display server instead of sitting in the CUDA caching allocator.
    """
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception as e:  # pragma: no cover - best-effort cleanup
        logger.debug("empty_cache failed: %s", e)


def free_vram_mib() -> Optional[int]:
    """Currently free VRAM in MiB as the driver reports it, or None."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        free_bytes, _total = torch.cuda.mem_get_info()
        return free_bytes // MIB
    except Exception:
        return None
