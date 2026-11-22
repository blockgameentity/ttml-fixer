# TTML Fixer Backend

## Models

The backend uses four pieces of model weights:

| Name | Model | Used for |
|------|-------|----------|
| `asr` | Qwen3-ASR-1.7B | Speech-to-text transcription and automatic language detection |
| `aligner` | Qwen3-ForcedAligner-0.6B | Word-level forced alignment |
| `mms_fa` | torchaudio MMS_FA | Independent cross-check aligner |
| `demucs` | torchaudio Hybrid Demucs | Vocal stem separation |

All of them are **downloaded automatically**: on startup the backend fetches
whatever is missing (in the background, resumable, at most once per model),
and each model service also waits for its own weights before loading. You
never need to fetch weights by hand.

- HuggingFace models (`asr`, `aligner`) go to the standard HuggingFace cache
  (`~/.cache/huggingface`).
- Torchaudio models (`mms_fa`, `demucs`) go to the torch hub cache
  (`~/.cache/torch/hub`), exactly where torchaudio expects them.

`GET /api/models/status` reports the state of every model:
`pending`, `downloading`, `downloaded`, `failed`, `disabled`, or `mock`.

Set `TTML_FIXER_AUTO_DOWNLOAD=false` to disable automatic downloads (missing
models then fail their stage with a clear error instead of degrading), or
`TTML_FIXER_MOCK_MODELS=true` to skip all model loading entirely.

### GPU kernel settings

On GPU builds the backend applies kernel-level precision flags automatically
at startup (in `services/kernels.py`, called from `main.py`): TF32 fp32
matmuls, `cudnn.benchmark`, and `float32_matmul_precision="high"`. These are
cheap wins with no measurable accuracy cost for alignment workloads.

Two per-model knobs are exposed:

| Env var | Default | Effect |
|---|---|---|
| `TTML_FIXER_DEMUCS_FP32` | `false` | Keep Demucs in fp32. fp16 halves its VRAM and roughly doubles throughput but can emit audible artifacts on some mixes, so set this if you hear them. |
| `TTML_FIXER_TORCH_COMPILE` | `true` | Wrap Demucs and MMS_FA with `torch.compile(mode="default")`. On Windows there is no triton, so the portable `default` mode is used (not `reduce-overhead`); any compile failure degrades gracefully to eager. |

Separation and CTC cross-check chunk loops are batched (up to 8 chunks per
forward, `TTML_FIXER_DEMUCS_BATCH` / `TTML_FIXER_CTC_BATCH`), and the Qwen
windowed refinement aligns all windows in one padded batch. The MMS_FA model
runs fp16 and its emissions are cast back to fp32 before the CPU Viterbi
decode, so the tokenizer/aligner path is unchanged.

## Setup

```bash
cd backend
uv sync
```

Dependency reality (verified against `pyproject.toml` and `uv.lock`): Torch is
pinned to the **CPU-only wheels** — `torch==2.11.0` and `torchaudio==2.11.0`
resolve from the explicit `pytorch-cpu` index
(`https://download.pytorch.org/whl/cpu`) declared under `[tool.uv.sources]` and
pinned in `uv.lock`. The default Linux PyPI wheels bundle roughly 25 GB of CUDA
runtime libraries the CPU profile never uses, so the explicit index keeps the
installed footprint and the container image small; all other dependencies still
come from PyPI. The backend needs no NVIDIA driver, CUDA toolkit, or GPU to run
the CPU path, and no CUDA installation step exists or is required.

Verified CPU dependency/import path:

```bash
cd backend
uv sync --frozen --dev          # CPU torch from the pytorch-cpu index
uv run --frozen python -m ttml_fixer.config --json   # effective config, secrets redacted
TTML_FIXER_MOCK_MODELS=true TTML_FIXER_AUTO_DOWNLOAD=false TTML_FIXER_PRELOAD_MODELS=false \
  uv run --frozen pytest -q     # offline suite, no model downloads
```

A CUDA deployment may pin a compatible Torch index explicitly, but that is an
operator decision: this project configuration intentionally does not request it.

## CPU homelab profile (`TTML_FIXER_PROFILE`)

The conservative CPU profile from the project roadmap targets the shared
homelab host (Intel i5-10600KF, 48 GiB RAM, CPU only). It is a **named,
opt-in profile** — with `TTML_FIXER_PROFILE` unset the `default` profile
keeps the existing GPU-era behavior exactly.

```dotenv
# backend/.env
TTML_FIXER_PROFILE=homelab-cpu
```

See [`backend/.env.example`](.env.example) for every setting. Summary of the
`homelab-cpu` values (all validated and clamped; invalid values are rejected
with `ConfigError`, out-of-range values clamp deterministically):

| Setting | `default` | `homelab-cpu` |
|---|---:|---:|
| Torch intra-op / inter-op threads | 4 / 1 (unmanaged) | 4 / 1 (applied) |
| OMP/MKL threads | 4 (unmanaged) | 4 |
| OpenBLAS/NumExpr threads | 1 (unmanaged) | 1 |
| Device / dtype | `auto` / `fp16` | `cpu` / `fp32` |
| `torch.compile` / model preload | on / on | off / off |
| Qwen/Demucs/CTC batch item count | 8 | 1 |
| Transfer workers / decode workers | 4 / 4 | 2 / 1 |
| Queued unique work / per principal | 100 / 3 | 100 / 3 |
| Subscriber metadata | 1000 | 1000 |
| Upload / decoded media | 64 MiB / 15 min | 64 MiB / 15 min |
| Queue wait / processing deadline | 24 h / 2 h | 24 h / 2 h |
| Input spool / result cache | 8 GiB / 2 GiB | 8 GiB / 2 GiB |
| Disk reserve | 5 GiB | 5 GiB |
| Worker memory ceiling | 32 GiB | 32 GiB (reduced on smaller hosts) |
| Job / result retention | 7 d / 30 d | 7 d / 30 d |

Existing environment names remain valid aliases (e.g.
`TTML_FIXER_DOWNLOAD_CONCURRENCY` for `TTML_FIXER_TRANSFER_WORKERS`,
`TTML_FIXER_DEMUCS_BATCH`, `TTML_FIXER_MODEL_DEVICE`, and the standard
`OMP_NUM_THREADS` family). Resolution order is canonical name → aliases →
profile default; explicit values always win.

Thread and device behavior:

- `ttml_fixer.main` exports the thread-pool environment
  (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `NUMEXPR_NUM_THREADS`) **before any torch/native import** — thread pools
  are sized at import, so this must precede service imports.
- `ttml_fixer.config.worker_startup()` is the single worker-startup hook that
  applies torch intra/inter-op thread limits once per process (idempotent;
  never call it per job — torch thread settings are process-global).
- Thread settings clamp to the available CPU budget (cgroup quota, CPU
  affinity, `os.cpu_count()`; override with `TTML_FIXER_CPU_BUDGET`), and the
  worker memory ceiling reduces when detected/cgroup memory is lower.

Effective-config diagnostics (`python -m ttml_fixer.config`, `--json` for
compact output) redact secret values (cookie files, browser cookie sources,
tokens) and distinguish the *requested* device/configuration from the
*initialized worker state* actually applied by the worker startup hook.

## Run

```bash
uv run uvicorn ttml_fixer.main:app --host 127.0.0.1 --port 8000 --reload
```

### Docker Compose deployment

From the repository root, Docker Compose runs one enqueue-only API and one
inference worker, using separate named volumes for SQLite/spool, result cache,
and model cache. The host port binds to loopback by default and no cookie file
or API token is required for local mode:

```bash
cp docker-compose.env.example .env
docker compose config --quiet
docker compose up --build -d
```

The Dockerfile uses BuildKit cache mounts. Docker Engine with Compose v2
normally enables BuildKit automatically. If it has been disabled, enable it
before building. On Linux or macOS:

```bash
export DOCKER_BUILDKIT=1
export COMPOSE_DOCKER_CLI_BUILD=1
docker compose up --build -d
```

Or run the build in one command:

```bash
DOCKER_BUILDKIT=1 COMPOSE_DOCKER_CLI_BUILD=1 docker compose up --build -d
```

Verify that the Buildx plugin is available with `docker buildx version`. If
that command fails, install the Docker Buildx and Compose plugins for your
Linux distribution before retrying. On Windows PowerShell:

```powershell
$env:DOCKER_BUILDKIT = "1"
$env:COMPOSE_DOCKER_CLI_BUILD = "1"
docker compose up --build -d
```

From Windows Command Prompt, use the equivalent commands:

```bat
set DOCKER_BUILDKIT=1
set COMPOSE_DOCKER_CLI_BUILD=1
docker compose up --build -d
```

Cookies are an optional authorized-access feature. To use them with Compose,
explicitly combine `docker-compose.yml` and `docker-compose.cookies.yml` and
provide `YOUTUBE_COOKIES_FILE` outside the repository. The read-only secret is
mounted only into the worker, which creates a private writable temporary copy
for yt-dlp. The image runs as an unprivileged user and uses the CPU dependencies
from `pyproject.toml`; see `../docs/deployment.md` and
`../docs/security.md` before public hosting.

The image installs `yt-dlp[default,deno]` from `pyproject.toml` and `uv.lock`.
The `deno` extra supplies the Deno executable and the `default` extra supplies
`yt-dlp-ejs`, so neither needs a separate Compose service or system package.
For cookie or browser-authenticated YouTube requests, the backend enables Deno
and the `ejs:github` remote component. The packaged solver is present in the
image, while yt-dlp may fetch a newer solver component on first use. The named
cache volume persists Deno and yt-dlp caches, but the host still needs outbound
GitHub access for that first remote fetch.

### Optional Nuitka build

The normal Python and Uvicorn workflow remains the supported default. For a
deployment that benefits from a compiled launcher, install the opt-in build
group and create a standalone artifact:

```bash
uv sync --group nuitka
./build_nuitka.sh
./run_nuitka.sh
```

The Windows equivalents are `build_nuitka.cmd` and `run_nuitka.cmd`. The build
is standalone by default because Torch, torchaudio, FFmpeg, and CUDA DLLs are
easier to inspect and update in a directory. `build_nuitka.py --onefile` is an
explicit opt-in after validating the standalone artifact on the target host.
Nuitka is not installed by `uv sync` and is not required for development or
runtime execution. Windows CUDA/DLL behavior should be validated on Windows.

Line grouping is local and requires no GGUF weights, llama-server binary, or
external formatter process. The default feature-rich ranker uses constrained
dynamic programming over timing gaps, punctuation, approximate display width,
function-word boundaries, confidence, and optional onset/beat diagnostics.
Set `TTML_FIXER_FORMATTER_MODE=learned` to add a tiny CPU XGBoost boundary
model. It bootstraps from synthetic examples and adapts from source line breaks
already supplied by learned-mode jobs, so it needs no downloaded model or
external dataset. Set `TTML_FIXER_FORMATTER_MODE=deterministic` for the simpler
pause-and-length baseline.

The ranker can be tuned with `TTML_FIXER_FORMATTER_TARGET_WORDS`,
`TTML_FIXER_FORMATTER_MIN_WORDS`, `TTML_FIXER_FORMATTER_MAX_WORDS`,
`TTML_FIXER_FORMATTER_GAP_MS`, `TTML_FIXER_FORMATTER_TARGET_CHARS`,
`TTML_FIXER_FORMATTER_MIN_CHARS`, and `TTML_FIXER_FORMATTER_MAX_CHARS`.

Sentence refinement batches are bounded by `TTML_FIXER_ALIGN_BATCH_MAX_SEGMENTS`
and `TTML_FIXER_ALIGN_BATCH_MAX_SECONDS`, preventing long lyric sheets from
creating an unbounded padded GPU batch. Provider-supplied LRCLIB line times,
when explicitly enabled, are used only as weak line-level anchors and never as
word-level truth.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | API liveness, independent of worker/model readiness |
| GET | `/ready` | Processing readiness; protected in public mode |
| GET | `/metrics` | Aggregate low-cardinality operational metrics |
| GET | `/api/models/status` | Download state of each model |
| POST | `/api/upload` | Upload audio file (multipart: `file`, optional `lyrics` / `sentences`) |
| POST | `/api/sync-from-search` | Search YouTube Music with track metadata, download via `yt-dlp`, and sync it (JSON: `title`, `artist`, `album`, `duration_ms`, `spotify_uri`, optional `lyrics`, `sentences`) |
| GET | `/api/status/{job_id}` | Get job status and results |
| GET | `/api/download/{job_id}` | Download the generated TTML file (owner-scoped) |
| POST | `/api/cancel/{job_id}` | Cancel/detach this owner's subscription |
| GET | `/api/result-by-recording/{recording_id}` | Owner-scoped result lookup |
| POST | `/api/feedback` | Opt-in, bounded presentation feedback |

### Durable submission, polling, and overload responses

Upload and search requests are admitted onto the durable job queue: the
response acknowledges safe spooling and queue admission (it does not wait for
model execution) and carries the legacy `id`/`message` fields plus additive
`queue` metadata (`state`, `jobs_ahead`, `age_s`, `worker_state`, and
`eta_s: null` — wait estimates stay *unknown* until real service history
exists). Status responses keep every legacy field and add `terminal_reason`
and the same advisory `queue` object; `GET /api/status/{id}?summary=1`
returns a compact poll payload and unchanged polls may send `If-None-Match`
to receive `304` with the current `ETag`. Polling works after an API restart
until job metadata expiry (`TTML_FIXER_JOB_RETENTION_S`). Requests are
owner-scoped: local-only mode accepts `X-Ttml-Fixer-Principal` as a development
identity, while `TTML_FIXER_PUBLIC_INSTANCE=true` requires a bearer token and
derives the owner from its token record. Public mode refuses missing tokens or
wildcard CORS. See `../docs/security.md` for authentication, CORS, proxy, and
rate-limit settings.

Overload is rejected with structured JSON bodies
`{"detail", "code", "retry_after_s"}` and, for 429/503, a `Retry-After`
header:

| Status | `code` | Meaning |
|--------|--------|---------|
| 429 | `principal_quota_exceeded` | Per-principal queued-or-running bound (`TTML_FIXER_MAX_ACTIVE_PER_PRINCIPAL`, default 3) |
| 503 | `queue_full` | Global unique queued-work bound (`TTML_FIXER_MAX_QUEUED_WORK`, default 100) |
| 503 | `subscriber_limit` | Global active request/subscriber metadata bound (`TTML_FIXER_MAX_SUBSCRIBERS`, default 1000) |
| 503 | `insufficient_capacity` | Spool byte cap or disk reserve would be touched |
| 413 | `payload_too_large` | Upload exceeds `TTML_FIXER_MAX_UPLOAD_BYTES` (also enforced at the ASGI streaming boundary before multipart parsing) |

Duplicate requests for the same input join the live work item as
subscribers; subscribers consume quota exactly like new work, so
deduplication is never a bypass. Scheduling is round-robin across principals
with FIFO within each principal. A client disconnect releases the upload
reservation and never cancels durable work still needed by other
subscribers.

### Version-specific lyrics and TTML caching

Completed search results are keyed by the recording identity, including the
Spotify URI, ISRC/provider recording ID when available, normalized metadata,
duration, and explicit or derived version tags such as `live`, `remix`, and
`remaster`. The lyric-reconciliation cache carries the same identity, so a
different recording version cannot reuse an ASR reconciliation from another
one. Query-only compatibility requests without a stable identity are not
written to the durable result cache.

### yt-dlp (for `/api/sync-from-search`)

The search endpoint uses the title, artist, album, duration, and Spotify URI
sent by the Spicetify extension to search YouTube Music through the
[`yt-dlp`](https://github.com/yt-dlp/yt-dlp) Python API. It selects the best
matching result, extracts WAV audio, and verifies the downloaded duration
matches the expected Spotify duration before aligning. Duration probing invokes
`ffprobe` directly with byte-level output handling so non-ASCII media metadata
cannot be mis-decoded by the Windows locale. If `ffmpeg` or `ffprobe` is not
already on `PATH`, the backend uses
[`ffmpeg-downloader`](https://pypi.org/project/ffmpeg-downloader/) to install a
cached build and adds its binary directory to the current process `PATH`
automatically. No `yt-dlp`, `ffmpeg`, or `ffprobe` CLI installation is needed:

```bash
uv sync                     # installs yt-dlp, its EJS solver/Deno, and ffmpeg helpers
```

Alignment is vocal-only. Hybrid Demucs separation is mandatory, and a
separation or Demucs-load failure fails the job rather than falling back to
aligning the full mix.

YouTube may require signed-in cookies when it presents its "confirm you're not
a bot" challenge. The backend loads `backend/.env` automatically and supports
either of these opt-in settings:

```dotenv
# Preferred: an exported Netscape-format cookies.txt file. Use an absolute path
# on Windows so the value does not depend on the directory uvicorn starts in.
TTML_FIXER_YTDLP_COOKIE_FILE=C:/Users/you/youtube-cookies.txt

# Safe fallback: read cookies from a local browser only when explicitly enabled.
# A profile is optional, for example firefox:default-release or edge:Default.
TTML_FIXER_YTDLP_COOKIES_FROM_BROWSER=firefox
```

The cookie file is preferred. If both settings are present, yt-dlp merges both
sources; if the configured file is missing, the explicitly selected browser is
used as the fallback. Browser access is never attempted unless that variable is
set. Keep `.env` and exported cookie files private. The repository ignores
`.env`, but place `cookies.txt` outside the repository and restart the backend
after changing either setting.

Search and media-transfer concurrency are intentionally separate. Metadata
searches default to 6 workers, while audio downloads default to 4 workers to
avoid excessive simultaneous streams and YouTube throttling. Both can be
overridden in `backend/.env`:

```dotenv
TTML_FIXER_YTDLP_SEARCH_CONCURRENCY=6
TTML_FIXER_DOWNLOAD_CONCURRENCY=4
```

`uv sync` installs yt-dlp's official local EJS challenge solver and a managed
Deno runtime. These are required by current YouTube player challenges to expose
audio formats reliably; the backend does not enable yt-dlp's remote-component
download fallback.

The request body should contain `title`, `artist`, `album`, `duration_ms`, and
`spotify_uri`. The older `query` field remains accepted as a fallback for
clients that have not yet upgraded.

#### Authenticated YouTube cookies

If YouTube requires an authenticated session, set
`TTML_FIXER_YTDLP_COOKIE_FILE` in `backend/.env` to an absolute path to a
Netscape-format cookie export. The backend passes that file to yt-dlp for both
search and download requests. Leave it blank to use unauthenticated requests.

From a desktop with Firefox signed in to YouTube, close Firefox and run:

```bash
./scripts/extract_firefox_cookies.sh
```

The helper reads Firefox's local cookie database directly through yt-dlp. It
does not open YouTube or scrape a recommended video, so a members-only video
cannot interrupt the export.

The default output is `backend/youtube-cookies.txt`. Copy that file to the
headless server, set the environment variable to its server-side path, and
restrict the file to the service account (`chmod 600`). The export is a live
session secret. Do not commit it, expose it through an API, or paste its
contents into logs. Use `FIREFOX_PROFILE` or the script's second argument when
the cookies are in a non-default Firefox profile.

Authenticated extraction also allows yt-dlp to fetch its official EJS
challenge solver from the `yt-dlp/ejs` GitHub releases. yt-dlp caches the solver
after the first request. The server therefore needs outbound GitHub access when
the cached solver is not yet present.

Job statuses flow `pending → downloading → transcribing → aligning →
formatting → completed` (or `failed`). The `downloading` stage only appears
for the `/api/sync-from-search` path.
