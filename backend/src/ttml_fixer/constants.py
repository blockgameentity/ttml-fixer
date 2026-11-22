"""Central home for every backend constant and environment variable.

Every service used to read its own env vars and hardcode its own defaults, so
model repository ids, download URLs, cache paths, and tuning knobs were
scattered across nine modules. Everything lives here now:

* environment variable *names* (``ENV_*``)
* parsing helpers (:func:`env_bool`, :func:`env_int`, :func:`env_float`,
  :func:`env_str`)
* model repository ids, URLs, and the files that make a snapshot complete
* default paths and tuning defaults, overridable via environment variables
* call-time flag helpers for behavior that must stay dynamic (tests toggle
  ``TTML_FIXER_MOCK_MODELS`` between processes, and the eval suite toggles
  pipeline stages while a benchmark runs)

Services import what they need, e.g.::

    from ..constants import MOCK_MODE, DEMUCS_CHUNK_SECONDS as CHUNK_SECONDS

Values are read from the environment once at import time, which matches the
previous behavior of every module. Deployment-profile settings (CPU threads,
batch sizes, device/dtype, concurrency and storage caps) are resolved
centrally in :mod:`ttml_fixer.config`; the helpers below delegate to it so the
named profiles (``default``, ``homelab-cpu``) apply consistently.
"""

from __future__ import annotations

import os

from . import config as _config

# ---------------------------------------------------------------------------
# Environment variable names
# ---------------------------------------------------------------------------

ENV_MOCK_MODELS = "TTML_FIXER_MOCK_MODELS"
ENV_AUTO_DOWNLOAD = "TTML_FIXER_AUTO_DOWNLOAD"
ENV_VRAM_RESERVE_MIB = "TTML_FIXER_VRAM_RESERVE_MIB"
ENV_DISABLE_VRAM_GUARD = "TTML_FIXER_DISABLE_VRAM_GUARD"
ENV_MODEL_DEVICE = "TTML_FIXER_MODEL_DEVICE"
ENV_MODEL_MIN_FREE_VRAM_MIB = "TTML_FIXER_MODEL_MIN_FREE_VRAM_MIB"

ENV_ASR_MODEL = "TTML_FIXER_ASR_MODEL"
ENV_ASR_MAX_TOKENS = "TTML_FIXER_ASR_MAX_TOKENS"
ENV_ALIGNER_MODEL = "TTML_FIXER_ALIGNER_MODEL"
ENV_ALIGN_CHUNK_S = "TTML_FIXER_CHUNK_ALIGN_S"
ENV_ALIGN_BATCH_MAX_SEGMENTS = "TTML_FIXER_ALIGN_BATCH_MAX_SEGMENTS"
ENV_ALIGN_BATCH_MAX_SECONDS = "TTML_FIXER_ALIGN_BATCH_MAX_SECONDS"
ENV_REFINE_WINDOWS = "TTML_FIXER_REFINE_WINDOWS"
ENV_REFINE_WINDOW_WORDS = "TTML_FIXER_REFINE_WINDOW_WORDS"
ENV_REFINE_PAD_MS = "TTML_FIXER_REFINE_PAD_MS"

ENV_CTC_DELAY_MS = "TTML_FIXER_CTC_DELAY_MS"
ENV_CTC_CHUNK_S = "TTML_FIXER_CTC_CHUNK_S"
ENV_CTC_MIN_CONFIDENCE = "TTML_FIXER_CTC_MIN_CONFIDENCE"
ENV_CROSS_ALIGN = "TTML_FIXER_CROSS_ALIGN"

ENV_DEMUCS_CHUNK_S = "TTML_FIXER_DEMUCS_CHUNK_S"
ENV_DEMUCS_OVERLAP_S = "TTML_FIXER_DEMUCS_OVERLAP_S"
ENV_STEM_HPF = "TTML_FIXER_STEM_HPF"
ENV_STEM_HPF_HZ = "TTML_FIXER_STEM_HPF_HZ"
ENV_SEPARATE_VOCALS = "TTML_FIXER_SEPARATE_VOCALS"
ENV_DEMUCS_FP32 = "TTML_FIXER_DEMUCS_FP32"
ENV_DEMUCS_BATCH = "TTML_FIXER_DEMUCS_BATCH"

ENV_CTC_BATCH = "TTML_FIXER_CTC_BATCH"

ENV_TORCH_COMPILE = "TTML_FIXER_TORCH_COMPILE"

ENV_DURATION_PCT = "TTML_FIXER_DURATION_PCT"
ENV_DURATION_ABS_S = "TTML_FIXER_DURATION_ABS_S"
ENV_ENABLE_DOWNLOAD = "TTML_FIXER_ENABLE_DOWNLOAD"
ENV_YTDLP_COOKIE_FILE = "TTML_FIXER_YTDLP_COOKIE_FILE"

ENV_FORMATTER_MODE = "TTML_FIXER_FORMATTER_MODE"
ENV_FORMATTER_TARGET_WORDS = "TTML_FIXER_FORMATTER_TARGET_WORDS"
ENV_FORMATTER_MIN_WORDS = "TTML_FIXER_FORMATTER_MIN_WORDS"
ENV_FORMATTER_MAX_WORDS = "TTML_FIXER_FORMATTER_MAX_WORDS"
ENV_FORMATTER_GAP_MS = "TTML_FIXER_FORMATTER_GAP_MS"
ENV_FORMATTER_TARGET_CHARS = "TTML_FIXER_FORMATTER_TARGET_CHARS"
ENV_FORMATTER_MIN_CHARS = "TTML_FIXER_FORMATTER_MIN_CHARS"
ENV_FORMATTER_MAX_CHARS = "TTML_FIXER_FORMATTER_MAX_CHARS"

ENV_DOWNLOAD_CONCURRENCY = "TTML_FIXER_DOWNLOAD_CONCURRENCY"
ENV_YTDLP_SEARCH_CONCURRENCY = "TTML_FIXER_YTDLP_SEARCH_CONCURRENCY"
ENV_YTDLP_COOKIES_FROM_BROWSER = "TTML_FIXER_YTDLP_COOKIES_FROM_BROWSER"

ENV_CHECK_LYRICS = "TTML_FIXER_CHECK_LYRICS"
ENV_KEEP_MODELS_LOADED = "TTML_FIXER_KEEP_MODELS_LOADED"
ENV_PRELOAD_MODELS = "TTML_FIXER_PRELOAD_MODELS"
ENV_CACHE_RECONCILE = "TTML_FIXER_CACHE_RECONCILE"
ENV_LYRICS_PROVIDERS = "TTML_FIXER_LYRICS_PROVIDERS"
ENV_SKIP_DENSE_REFINE = "TTML_FIXER_SKIP_DENSE_REFINE"
ENV_DENSE_MAX_WORDS = "TTML_FIXER_DENSE_MAX_WORDS"
ENV_DENSE_GAP_MAX_MS = "TTML_FIXER_DENSE_GAP_MAX_MS"
ENV_MAX_CONCURRENT_JOBS = "TTML_FIXER_MAX_CONCURRENT_JOBS"

ENV_VOICED_FLOOR = "TTML_FIXER_VOICED_FLOOR"
ENV_MAX_SNAP_MS = "TTML_FIXER_MAX_SNAP_MS"
ENV_SNAP_GAP_WIDEN_MS_PER_S = "TTML_FIXER_SNAP_GAP_WIDEN_MS_PER_S"
ENV_SNAP_GAP_CEIL_MS = "TTML_FIXER_SNAP_GAP_CEIL_MS"
ENV_SPECTRAL_FLUX = "TTML_FIXER_SPECTRAL_FLUX"
ENV_PITCH_ONSETS = "TTML_FIXER_PITCH_ONSETS"
ENV_SNAP_ONSETS = "TTML_FIXER_SNAP_ONSETS"
ENV_BOUNDARY_REFINER = "TTML_FIXER_BOUNDARY_REFINER"
ENV_BEAT_REFINEMENT = "TTML_FIXER_BEAT_REFINEMENT"
ENV_BEAT_PRIOR_STRENGTH = "TTML_FIXER_BEAT_PRIOR_STRENGTH"
ENV_BEAT_MAX_SHIFT_MS = "TTML_FIXER_BEAT_MAX_SHIFT_MS"

# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_TRUE = ("1", "true", "yes")


def env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean env var, treating 1/true/yes as true."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in _TRUE


def env_int(name: str, default: int) -> int:
    """Parse an integer env var, falling back to ``default`` on garbage."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    """Parse a float env var, falling back to ``default`` on garbage."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def env_str(name: str, default: str) -> str:
    """Read a string env var, falling back to ``default`` when unset."""
    raw = os.environ.get(name)
    return raw if raw is not None and raw.strip() else default


# ---------------------------------------------------------------------------
# Model repositories, URLs and snapshot contents
# ---------------------------------------------------------------------------

#: Speech-to-text model (HuggingFace repo id). Overridable so a quantised or
#: distilled variant can be swapped in without code changes.
ASR_MODEL_ID = env_str(ENV_ASR_MODEL, "Qwen/Qwen3-ASR-1.7B")

#: Word-level forced aligner (HuggingFace repo id).
ALIGNER_MODEL_ID = env_str(ENV_ALIGNER_MODEL, "Qwen/Qwen3-ForcedAligner-0.6B")

#: Vocal separation weights (torchaudio's Hybrid Demucs), served by pytorch.
DEMUCS_URL = "https://download.pytorch.org/torchaudio/models/hdemucs_high_trained.pt"
#: Where torchaudio caches that asset (``torchaudio.utils._download_asset``).
DEMUCS_CACHE_KEY = "models/hdemucs_high_trained.pt"

#: Cross-check aligner weights (Meta's MMS), served by Facebook.
MMS_FA_URL = "https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt"
#: Where torch's ``load_state_dict_from_url`` caches that asset.
MMS_CACHE_FILENAME = "model.pt"

#: Weight files that must all be present for a snapshot to count as
#: downloaded. Checking the whole snapshot is unreliable: huggingface_hub's
#: cached metadata only knows the files it has seen, so a partial snapshot
#: can falsely satisfy ``local_files_only`` and would then fail at load time.
ASR_REQUIRED_FILES = [
    "model.safetensors.index.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
]
ALIGNER_REQUIRED_FILES = ["model.safetensors"]

#: Read chunk size for the plain-URL downloads (demucs, MMS).
DOWNLOAD_CHUNK_BYTES = 1024 * 1024

#: A weight file smaller than this is a stub from an interrupted transfer,
#: not a usable model. The smallest real checkpoint is hundreds of MiB.
MIN_WEIGHT_BYTES = 1024 * 1024

# ---------------------------------------------------------------------------
# Global switches (import-time)
# ---------------------------------------------------------------------------

#: Skip all model loading (mock implementations instead).
MOCK_MODE = env_bool(ENV_MOCK_MODELS, False)

#: Fetch missing model weights automatically at startup / first use.
AUTO_DOWNLOAD = env_bool(ENV_AUTO_DOWNLOAD, True)

#: Whether the fixed-shape torchaudio models (Demucs, MMS_FA) are wrapped with
#: ``torch.compile(mode="default")`` at load (T1.4). Defaults on because the
#: compile cost is paid once at load and amortised over every job. On Windows
#: there is no ``triton``, so ``reduce-overhead`` is avoided in favour of the
#: portable ``default`` mode, and any compile failure degrades gracefully to
#: eager. Set ``TTML_FIXER_TORCH_COMPILE=false`` to disable entirely.
#: Resolved through the named deployment profile (off in ``homelab-cpu``).
TORCH_COMPILE = _config.settings().torch_compile


# ---------------------------------------------------------------------------
# GPU memory guard
# ---------------------------------------------------------------------------

#: VRAM (MiB) held back for the display server, browsers and other GPU clients.
VRAM_RESERVE_MIB_DEFAULT = 2048

#: Never hand the models less than this, otherwise the reserve makes the app
#: pointless on small cards and we should fail loudly rather than thrash.
MIN_USABLE_VRAM_MIB = 1024


def compositor_reserve_mib() -> int:
    """MiB of VRAM to leave free for the display stack (call-time read)."""
    return env_int(ENV_VRAM_RESERVE_MIB, VRAM_RESERVE_MIB_DEFAULT)


def vram_guard_disabled() -> bool:
    """Whether the VRAM guard was switched off (call-time read)."""
    return env_bool(ENV_DISABLE_VRAM_GUARD, False)


def model_device_mode() -> str:
    """Return the model placement policy: ``auto``, ``cuda`` or ``cpu``.

    ``auto`` keeps resident models on CUDA while there is enough *currently
    free* VRAM, then places subsequent models in system RAM.  ``cuda`` and
    ``cpu`` are explicit overrides for benchmarking and constrained machines
    (the ``homelab-cpu`` profile requests ``cpu``). The value is read at call
    time so a service restart is not required when a launcher changes the
    environment before the next load. Invalid values are rejected with
    :class:`ttml_fixer.config.ConfigError`.
    """
    return _config.settings().model_device


def model_min_free_vram_mib() -> int:
    """Minimum free VRAM before ``auto`` moves a model to system RAM.

    The 15 GiB default matches the practical all-model resident footprint of
    this project and leaves room for the active job's temporary tensors.
    """
    return max(0, env_int(ENV_MODEL_MIN_FREE_VRAM_MIB, 15 * 1024))


# ---------------------------------------------------------------------------
# Audio downloader (yt-dlp / YouTube Music path)
# ---------------------------------------------------------------------------

#: How much the downloaded audio may differ from the expected (Spotify)
#: duration. Larger of a percentage and an absolute slack, to cover encoder
#: padding and rounding. Anything wider is almost certainly a different
#: version (live, remix, radio edit) and should not be aligned.
DURATION_TOLERANCE_PCT = env_float(ENV_DURATION_PCT, 5.0)
DURATION_TOLERANCE_ABS_S = env_float(ENV_DURATION_ABS_S, 8.0)

#: Whether the yt-dlp downloader is allowed to run at all.
DOWNLOAD_ENABLED = env_bool(ENV_ENABLE_DOWNLOAD, True)

#: Optional Netscape-format cookie export used by yt-dlp for YouTube requests.
#: Keep this as a path rather than putting cookie values directly in the env so
#: the secret remains manageable and can be rotated by replacing one file.
YTDLP_COOKIE_FILE = os.path.expanduser(env_str(ENV_YTDLP_COOKIE_FILE, ""))


def download_concurrency() -> int:
    """Max concurrent yt-dlp downloads (TTML_FIXER_DOWNLOAD_CONCURRENCY).

    Bounds how many ``yt-dlp`` subprocesses run at once via the downloader's
    thread pool, and how many download slots ``process_from_search`` hands out.
    The download for one job is deliberately outside the GPU job semaphore so
    a later job's download can overlap an earlier job's GPU stages. Resolved
    through the named deployment profile (``TTML_FIXER_TRANSFER_WORKERS`` is
    the profile name; ``TTML_FIXER_DOWNLOAD_CONCURRENCY`` is kept as an alias)
    and clamped to a sane minimum of 1.
    """
    return _config.settings().transfer_workers


def ytdlp_search_concurrency() -> int:
    """Max concurrent YouTube Music search variants.

    Searches are lightweight metadata requests, so their default can safely be
    higher than the media download limit. Keeping a separate pool prevents slow
    or blocked searches from occupying download workers.
    """
    return max(1, env_int(ENV_YTDLP_SEARCH_CONCURRENCY, 6))


def formatter_mode() -> str:
    """Return the local line-grouping strategy.

    ``ranker`` is the default feature-rich Phase 2 strategy. ``learned`` adds
    the self-contained online boundary prior to the same constrained DP.
    ``deterministic`` selects the simpler Phase 1 pause-and-length baseline.
    """
    mode = env_str(ENV_FORMATTER_MODE, "ranker").strip().lower()
    return mode if mode in {"ranker", "learned", "deterministic"} else "ranker"


def formatter_target_words() -> int:
    """Preferred lyric words per displayed line."""
    return max(1, env_int(ENV_FORMATTER_TARGET_WORDS, 7))


def formatter_min_words() -> int:
    """Minimum words for non-final ranked lines."""
    return max(1, env_int(ENV_FORMATTER_MIN_WORDS, 3))


def formatter_max_words() -> int:
    """Hard maximum words per displayed line."""
    return max(1, env_int(ENV_FORMATTER_MAX_WORDS, 10))


def formatter_gap_ms() -> int:
    """Timing gap treated as a strong phrase-boundary feature."""
    return max(1, env_int(ENV_FORMATTER_GAP_MS, 700))


def formatter_target_chars() -> int:
    """Preferred approximate display width of a lyric line."""
    return max(1, env_int(ENV_FORMATTER_TARGET_CHARS, 42))


def formatter_min_chars() -> int:
    """Minimum approximate display width for non-final ranked lines."""
    return max(1, env_int(ENV_FORMATTER_MIN_CHARS, 16))


def formatter_max_chars() -> int:
    """Soft maximum approximate display width of a lyric line."""
    return max(1, env_int(ENV_FORMATTER_MAX_CHARS, 60))


# ---------------------------------------------------------------------------
# Transcription (Qwen3-ASR)
# ---------------------------------------------------------------------------

#: Songs are long; allow plenty of tokens for a full transcript.
ASR_MAX_NEW_TOKENS = env_int(ENV_ASR_MAX_TOKENS, 1024)


# ---------------------------------------------------------------------------
# Forced alignment (Qwen3-ForcedAligner)
# ---------------------------------------------------------------------------

#: The aligner is documented to handle up to five minutes of speech per call.
ALIGN_MAX_SECONDS = 300.0

#: Target seconds per alignment chunk when the audio is longer than
#: ``ALIGN_MAX_SECONDS``. Splitting at silent gaps keeps each chunk coherent
#: so the aligner never has to place a word across a cut.
ALIGN_TARGET_CHUNK_SECONDS = env_float(ENV_ALIGN_CHUNK_S, 180.0)

# Sentence refinement uses a padded batch. Keep both dimensions bounded so a
# long lyric sheet cannot create a single VRAM spike just because every
# sentence is individually short.
ALIGN_BATCH_MAX_SEGMENTS_DEFAULT = 8
ALIGN_BATCH_MAX_SECONDS_DEFAULT = 120.0


def align_batch_max_segments() -> int:
    """Maximum sentence segments sent to one forced-aligner call.

    Resolved through the named deployment profile (1 in ``homelab-cpu``);
    ``TTML_FIXER_BATCH_ITEM_COUNT`` acts as a shared fallback for the batch
    knobs.
    """
    return _config.settings().aligner_batch_segments


def align_batch_max_seconds() -> float:
    """Maximum combined audio duration sent to one forced-aligner call."""
    return max(0.1, env_float(ENV_ALIGN_BATCH_MAX_SECONDS, ALIGN_BATCH_MAX_SECONDS_DEFAULT))

#: Whether two-pass windowed refinement runs after the first alignment.
ALIGN_REFINE_WINDOWS = env_bool(ENV_REFINE_WINDOWS, True)

#: Words per refinement window. Small enough that each window is locally
#: dense, large enough that the aligner has context (two or three lines).
ALIGN_REFINE_WINDOW_WORDS = env_int(ENV_REFINE_WINDOW_WORDS, 8)

#: Padding (ms) added to each side of a refinement window so the word edges
#: are not trimmed and the aligner has a little run-up / run-out.
ALIGN_REFINE_WINDOW_PAD_MS = env_int(ENV_REFINE_PAD_MS, 300)

#: Private fallback for lyrics-supplied jobs where no ASR language is available.
#: Audio-only jobs use Qwen ASR's automatic language detection instead.
ALIGN_FALLBACK_LANGUAGE = "English"

#: Shortest duration a word may occupy. The aligner sometimes emits
#: zero-length tokens (notably the first word of a transcript); a span that
#: brief never renders in a player.
MIN_WORD_MS = 60


# ---------------------------------------------------------------------------
# Cross-check alignment (MMS_FA)
# ---------------------------------------------------------------------------

#: Systematic lag of CTC emissions behind the acoustics they describe,
#: measured on the synthetic bench where true boundaries are known exactly.
CTC_EMISSION_DELAY_MS = env_int(ENV_CTC_DELAY_MS, 50)

#: Seconds of audio per forward pass. Attention over a whole song is
#: quadratic in memory; chunking keeps it bounded and is exact here because
#: CTC scores each frame independently.
CTC_CHUNK_SECONDS = env_float(ENV_CTC_CHUNK_S, 60.0)

#: Mean CTC confidence below which this aligner's output is not trustworthy.
#: MMS_FA is trained on *speech*; on sung vocals confidence collapses and the
#: timings become actively misleading, so the confidence acts as a
#: self-diagnostic (see services/ctc_aligner.py for the measured regimes).
CTC_MIN_MEAN_CONFIDENCE = env_float(ENV_CTC_MIN_CONFIDENCE, 0.35)

#: Chunks per forward pass in the batched CTC emission loop (T1.3). The
#: torchaudio wav2vec2 backbone is not perfectly batch-invariant, so batched
#: emissions can differ from sequential ones by a small amount; the eval shows
#: no accuracy impact, but set ``TTML_FIXER_CTC_BATCH=1`` for strictly
#: identical cross-check emissions. The ``homelab-cpu`` profile starts at 1.
CTC_BATCH = _config.settings().ctc_batch


def cross_align_enabled() -> bool:
    """Whether the cross-check aligner should run (call-time read)."""
    return env_bool(ENV_CROSS_ALIGN, True)


# ---------------------------------------------------------------------------
# Vocal separation (Hybrid Demucs)
# ---------------------------------------------------------------------------

#: Hybrid Demucs is trained at 44.1 kHz; feeding it 16 kHz audio degrades it.
DEMUCS_SR = 44100

#: Seconds of audio per forward pass, and the overlap blended between chunks.
#: Chunking bounds VRAM independently of song length; the overlap prevents an
#: audible seam at chunk boundaries from being read as a vocal onset.
DEMUCS_CHUNK_SECONDS = env_float(ENV_DEMUCS_CHUNK_S, 20.0)
DEMUCS_OVERLAP_SECONDS = env_float(ENV_DEMUCS_OVERLAP_S, 4.0)

#: Chunks per forward pass in the batched separation loop (T1.3). Demucs is
#: robust to fp16 batching and VRAM per chunk is negligible (B x 20 s x 2 ch x
#: fp16), so a batch of 8 is safe on any modern GPU. The ``homelab-cpu``
#: profile starts at 1 (see :mod:`ttml_fixer.config`).
DEMUCS_BATCH = _config.settings().demucs_batch

#: Keep Demucs in fp32. fp16 halves its VRAM and roughly doubles throughput,
#: but can emit audible artifacts on some mixes, so the fp32 escape hatch stays
#: available (T1.2). Derived from the profile's ``model_dtype`` (the legacy
#: ``TTML_FIXER_DEMUCS_FP32`` name is an alias for it).
DEMUCS_FP32 = _config.settings().model_dtype == "fp32"

#: Whether to high-pass the separated stem to remove sub-bass mud that can
#: produce false onsets and blur consonant attacks, and the cutoff (Hz).
#: 80 Hz keeps vocal fundamentals while cutting mains hum and sub-bass bleed.
STEM_HPF_ENABLED = env_bool(ENV_STEM_HPF, False)
STEM_HPF_CUTOFF_HZ = env_float(ENV_STEM_HPF_HZ, 80.0)


def separate_vocals_enabled() -> bool:
    """Whether vocal separation should run (call-time read).

    On by default: the benchmark shows it is the single largest accuracy win
    for real music. The aligner fails closed when this is disabled instead of
    silently using the full mix.
    """
    return env_bool(ENV_SEPARATE_VOCALS, True)


# ---------------------------------------------------------------------------
# Onset snapping
# ---------------------------------------------------------------------------

#: Fraction of peak vocal energy above which a frame counts as voiced.
VOICED_FLOOR = env_float(ENV_VOICED_FLOOR, 0.04)

#: How far a boundary may be moved. Beyond this the "onset" is more likely to
#: belong to a different word, and snapping would introduce a new error
#: rather than remove one.
MAX_SNAP_MS = env_int(ENV_MAX_SNAP_MS, 120)

#: When the preceding silence is at least this long, widen the snap window
#: beyond the default, because the aligner's prediction can drift further off
#: when re-entering from a long gap. The window scales linearly with the gap.
SNAP_GAP_WIDEN_MS_PER_S = env_float(ENV_SNAP_GAP_WIDEN_MS_PER_S, 30.0)
SNAP_GAP_WIDEN_CEIL_MS = env_int(ENV_SNAP_GAP_CEIL_MS, 200)


def snap_onsets_enabled() -> bool:
    """Whether onset snapping should run (call-time read)."""
    return env_bool(ENV_SNAP_ONSETS, True)


def boundary_refinement_enabled() -> bool:
    """Whether the opt-in 10 ms boundary refiner should run."""
    return env_bool(ENV_BOUNDARY_REFINER, False)


def beat_refinement_enabled() -> bool:
    """Whether local tempo and beat evidence may weakly refine boundaries."""
    return env_bool(ENV_BEAT_REFINEMENT, False)


def beat_prior_strength() -> float:
    """Weak-prior strength, read at call time for benchmark ablations."""
    return max(0.0, min(1.0, env_float(ENV_BEAT_PRIOR_STRENGTH, 0.15)))


def beat_max_shift_ms() -> float:
    """Maximum beat-prior correction in milliseconds."""
    return max(0.0, env_float(ENV_BEAT_MAX_SHIFT_MS, 30.0))


def spectral_flux_enabled() -> bool:
    """Whether the spectral-flux detector should run (call-time read).

    Off by default: on clean speech it adds many low-energy consonant
    candidates that compete with the strong energy onsets and pull a few
    words off. Enable for real singing where RMS energy misses
    plosive/fricative attacks mid-phrase.
    """
    return env_bool(ENV_SPECTRAL_FLUX, False)


def pitch_onsets_enabled() -> bool:
    """Whether pitch-based onset detection (pyin) should run (call-time read).

    Off by default to avoid the extra lib dependency at import time unless
    requested.
    """
    return env_bool(ENV_PITCH_ONSETS, False)


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------


def check_lyrics_enabled() -> bool:
    """Whether to verify supplied lyrics against the audio before aligning."""
    return env_bool(ENV_CHECK_LYRICS, True)


def lyrics_providers_enabled() -> bool:
    """Whether authorized lyric-provider lookup may run when lyrics are absent.

    Disabled by default so a deployment must explicitly review provider terms,
    credentials, retention, and remote-network policy before enabling lookup.
    """
    return env_bool(ENV_LYRICS_PROVIDERS, False)


def keep_models_loaded() -> bool:
    """Whether to keep every loaded pipeline model resident between jobs.

    Unloading everything after each job minimises VRAM but forces a reload on
    every request. The default keeps the transcriber, aligner, separator, CTC
    cross-check warm. ``model_device_mode()`` automatically
    places newly loaded models in system RAM when free VRAM is low, so this can
    stay enabled on machines with competing GPU workloads.
    """
    return env_bool(ENV_KEEP_MODELS_LOADED, True)


def preload_models() -> bool:
    """Whether to warm aligner/transcriber/demucs into VRAM at startup.

    On by default: the loads overlap idle startup time, so the first job no
    longer pays a multi-second load. Each model is loaded sequentially and
    respects the VRAM guard, and a job arriving mid-preload just takes the GPU
    lease in the normal way. Set ``TTML_FIXER_PRELOAD_MODELS=false`` to keep the
    lazy per-job loading behaviour. Resolved through the named deployment
    profile (off in ``homelab-cpu``).
    """
    return _config.settings().model_preload


def reconcile_cache_enabled() -> bool:
    """Whether to memoise the lyric-reconcile ASR result per (lyrics, audio).

    On by default: it is a pure cache, returning the exact same reconciliation
    that a fresh ASR pass would, so an identical retry of the same track
    skips the expensive ASR+reconcile step without changing any timings.
    """
    return env_bool(ENV_CACHE_RECONCILE, True)


#: Average words per sentence at or below which a sentence window is treated as
#: already word-dense (so few words that per-sentence alignment adds little).
DENSE_MAX_WORDS_DEFAULT = 2.0
#: Average inter-sentence gap (ms) at or below which gaps are "tiny".
DENSE_GAP_MAX_MS_DEFAULT = 150


def skip_dense_refine_enabled() -> bool:
    """Whether to skip aligner refinement for already word-dense sentences.

    Default OFF: when sentences are short and tightly packed, skipping the
    per-sentence forced-alignment pass and keeping the even distribution is a
    real accuracy risk, so it stays disabled until validated on the accuracy
    bench (eval/run.py). Enable with ``TTML_FIXER_SKIP_DENSE_REFINE=true``.
    """
    return env_bool(ENV_SKIP_DENSE_REFINE, False)


def dense_max_words() -> float:
    """Max average words per sentence treated as word-dense."""
    return env_float(ENV_DENSE_MAX_WORDS, DENSE_MAX_WORDS_DEFAULT)


def dense_gap_max_ms() -> float:
    """Max average inter-sentence gap (ms) treated as tiny."""
    return env_float(ENV_DENSE_GAP_MAX_MS, DENSE_GAP_MAX_MS_DEFAULT)


def max_concurrent_jobs() -> int:
    """Max jobs running their GPU stages at once (TTML_FIXER_MAX_CONCURRENT_JOBS).

    Additional jobs queue on a process-wide job semaphore; the plugin polls
    status anyway, so queueing is free. The GPU stage lease serialises actual
    inference, so a value above 1 mainly lets concurrent jobs overlap their
    CPU/IO stages (decode, download, onsets, TTML render) with another job's
    GPU work. Clamped to a sane minimum of 1. Resolved through the named
    deployment profile (1 in ``homelab-cpu``: one heavy job at a time).
    """
    return _config.settings().max_concurrent_jobs
