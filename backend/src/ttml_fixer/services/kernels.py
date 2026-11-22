"""Kernel-level GPU settings for the ML models (T1.1).

Applies cheap, high-impact backend flags once at startup so every model on the
GPU benefits, instead of each service having to remember to set them:

* ``torch.set_float32_matmul_precision("high")`` — enables TF32 for fp32
  matmuls on Ampere-and-newer, ~20-40% on the aligner/matmul-heavy paths with
  no measurable accuracy cost for this workload.
* ``torch.backends.cudnn.benchmark = True`` — autotunes cuDNN algorithms for
  the fixed shapes Demucs and MMS_FA use.
* ``torch.backends.cuda.matmul.allow_tf32 = True`` — TF32 for cuda matmuls.

All three are no-ops when CUDA is unavailable or when the relevant backend
does not exist, so calling :func:`apply` on a CPU-only build is safe. The VRAM
guard (:mod:`gpu_guard`) stays authoritative and is applied separately.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

#: Whether these settings have been applied, so repeated calls (e.g. tests
#: importing the app more than once) do not re-log.
_applied = False


def torch_compile_available() -> bool:
    """Whether ``torch.compile`` is worth enabling on this platform.

    ``torch.compile(mode="default")`` routes through the ``inductor`` backend,
    which needs ``triton`` for CUDA kernels. Windows CUDA builds ship no
    ``triton``, so compiling a CUDA model there fails on the first forward with
    ``TritonMissing`` (the failure surfaces lazily, not at ``torch.compile()``,
    so it cannot be caught with a load-time try/except). Detecting it up front
    lets the services fall back to eager cleanly. On CPU, inductor is a no-op
    anyway, so there is nothing to gain either.
    """
    if not torch.cuda.is_available():
        return False
    try:
        import triton  # noqa: F401
    except Exception:
        return False
    return True


def apply() -> None:
    """Apply the kernel-level precision/benchmark flags. Idempotent."""
    global _applied
    if _applied:
        return

    # TF32 for fp32 matmuls on Ampere+. No-op on CPU-only builds and on GPUs
    # without TF32 support.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    # Autotune cudnn for the fixed input shapes Demucs and MMS_FA feed it.
    torch.backends.cudnn.benchmark = True

    _applied = True
    logger.info(
        "Kernel settings applied: TF32 matmul, cudnn.benchmark, "
        "float32_matmul_precision=high."
    )
