"""Serialise GPU model stages across concurrent jobs.

Why this module exists
----------------------
Before T2.1 the pipeline could run concurrent jobs only by racing them onto
the same GPU. The VRAM guard caps total memory, but two jobs doing inference
at the same time still contend for the card and make each other slower, and
the singleton model objects (``_transcriber`` and ``_aligner``) are shared
process-wide: one job unloading "its" model could tear the model out from
under another job mid-inference.

T2.1 fixes this with two complementary mechanisms:

1. A **GPU stage lease**: an ``asyncio.Semaphore(1)`` that every stage which
   holds a GPU model acquires before running inference. Only one stage in the
   whole process is on the GPU at any moment, so concurrent jobs pipeline
   their CPU/IO work (decode, download, onsets, TTML render) while each GPU
   stage runs one at a time. CPU-only work never takes the lease.

2. **Per-job model ownership** (implemented in ``pipeline.py``): a job only
   releases models it actually loaded. ``release_stage_models`` therefore
   cannot unload another job's warm model.

The lease and the VRAM guard are complementary: the lease serialises
inference so concurrent jobs do not thrash the card; the guard still caps how
much VRAM this *process* may ever allocate, so the display server keeps its
reserve. The lease never relaxes that cap.

This module deliberately contains no reference to any concrete model service,
so it can import without pulling in torch or any model dependency.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from typing import AsyncIterator, Dict, Optional

logger = None  # assigned lazily to keep module import cheap

_loop_gpu_locks: Dict[int, asyncio.Semaphore] = {}
# Guard concurrent access to the per-loop map from worker threads.
_guard = threading.Lock()


def _get_or_create(loop: Optional[asyncio.AbstractEventLoop]) -> asyncio.Semaphore:
    """Return the process-wide GPU semaphore bound to ``loop``.

    An ``asyncio.Semaphore`` is bound to a specific event loop, and each loop
    needs its own instance. In production there is a single loop (the FastAPI
    loop), but tests create several loops over one process lifetime, so we key
    the map by loop to avoid ``RuntimeError: ... is bound to a different event
    loop`` across test loops. The first loop to touch the lease becomes the
    authoritative one for the process.
    """
    global logger
    if logger is None:
        import logging

        logger = logging.getLogger(__name__)

    if loop is None:
        loop = asyncio.get_event_loop()

    key = id(loop)
    with _guard:
        sem = _loop_gpu_locks.get(key)
        if sem is None:
            sem = asyncio.Semaphore(1)
            _loop_gpu_locks[key] = sem
    return sem


def reset() -> None:
    """Forget all per-loop semaphores (test helper only).

    Tests that need a clean lease state between loops can call this; production
    code never should.
    """
    with _guard:
        _loop_gpu_locks.clear()


@contextlib.asynccontextmanager
async def gpu_lease(
    label: str = "gpu",
    loop: Optional[asyncio.AbstractEventLoop] = None,
) -> AsyncIterator[None]:
    """Acquire the GPU for the duration of one inference stage.

    Only one GPU stage runs at a time process-wide. Blocks asynchronously
    (releasing the event loop) until the GPU is free, so a waiting job's
    CPU/IO stages keep running while it waits.

    Args:
        label: Human-readable stage name, used only for debug logging.
        loop: Event loop whose semaphore to use. Defaults to the running loop.

    Yields:
        Nothing; the caller runs its GPU work inside the ``async with`` body.
    """
    sem = _get_or_create(loop)
    if logger is not None:
        logger.debug("GPU lease: waiting for %s", label)
    await sem.acquire()
    if logger is not None:
        logger.debug("GPU lease: acquired %s", label)
    try:
        yield
    finally:
        sem.release()
        if logger is not None:
            logger.debug("GPU lease: released %s", label)
