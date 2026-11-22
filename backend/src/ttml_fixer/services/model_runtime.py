"""Runtime model placement for mixed GPU/system-memory deployments.

The pipeline intentionally keeps model objects resident, but a resident object
can live in system RAM when another application has consumed the available
VRAM. This module centralises that decision for torch models.
"""

from __future__ import annotations

import logging

from ..constants import model_device_mode, model_min_free_vram_mib
from . import gpu_guard

logger = logging.getLogger(__name__)


def resolve_model_device(requested: str = "cuda") -> str:
    """Resolve a service's requested device using the live VRAM budget.

    ``auto`` is deliberately conservative: if the driver reports less than
    the configured free-VRAM floor, the model is loaded on CPU and remains
    resident in system RAM.  An unknown free-VRAM value does not force CPU,
    preserving normal CUDA behavior on builds without ``mem_get_info``.
    """
    requested = (requested or "cuda").strip().lower()
    if requested.startswith("cpu"):
        return "cpu"

    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a runtime dependency
        return "cpu"

    if not torch.cuda.is_available():
        return "cpu"

    mode = model_device_mode()
    if mode == "cpu":
        return "cpu"
    if mode == "cuda":
        return "cuda"

    free_mib = gpu_guard.free_vram_mib()
    minimum = model_min_free_vram_mib()
    if free_mib is not None and free_mib < minimum:
        logger.warning(
            "Only %d MiB VRAM is free (minimum %d MiB); loading the model in "
            "system RAM. Set TTML_FIXER_MODEL_DEVICE=cuda to override.",
            free_mib,
            minimum,
        )
        return "cpu"
    return "cuda"


def is_cuda_oom(error: BaseException) -> bool:
    """Return whether an exception is a recoverable CUDA allocation failure."""
    text = str(error).lower()
    return "out of memory" in text and ("cuda" in text or "cublas" in text)


__all__ = ["is_cuda_oom", "resolve_model_device"]
