# TTML Fixer

TTML Fixer is a local lyric-synchronization stack for [Spicetify](https://spicetify.app) and [Spicy Lyrics](https://github.com/Spikerko/spicy-lyrics). The Python backend turns audio and lyrics into word-level TTML. The companion Spicetify extension detects the current lyric sync level, sends work to the backend, and writes the generated TTML back into Spicy Lyrics.

The repository contains two components:

- `backend/`: a FastAPI service with the audio, transcription, alignment, formatting, download, and evaluation code.
- `spicy-ttml-sync/`: a TypeScript Spicetify extension bundled into `ttml-sync.mjs`.

This is a local-first project, not a hosted service by default. Accepted jobs, subscriptions, and artifacts are durable in local SQLite/spool storage; inference runs in one isolated worker when using the Compose deployment. The API and worker remain a single-host design with bounded queues and local recovery.

## Architecture

```mermaid
flowchart LR
    EXT["Spicetify extension<br/>spicy-ttml-sync"] -->|track metadata, lyrics, or audio| API["FastAPI API<br/>loopback:8000"]
    API --> DB["SQLite + artifact spool<br/>durable jobs/cache"]
    DB --> WORKER["One CPU inference worker"]
    WORKER --> DB
    DB --> JOB["Durable asynchronous processing job"]

    JOB -->|download mode| SEARCH["YouTube Music lookup<br/>yt-dlp + duration verification"]
    JOB -->|local audio modes| AUDIO["Audio decode"]
    SEARCH --> AUDIO

    AUDIO -->|audio-only mode| ASR["Qwen3-ASR-1.7B<br/>transcription + language detection"]
    AUDIO -->|alignment and refinement| ALIGN["Qwen3-ForcedAligner-0.6B<br/>word alignment"]
    ASR --> ALIGN
    LYRICS["Unsynced lyrics"] -->|align mode| ALIGN
    SENTENCES["Sentence-timed lyrics"] -->|refine mode| ALIGN

    AUDIO -->|enabled by default| DEMUCS["Hybrid Demucs<br/>vocal separation"]
    DEMUCS --> ALIGN
    ALIGN -->|enabled by default| MMS["MMS_FA<br/>alignment cross-check"]
    ALIGN --> REFINE["Onset, confidence, and<br/>provenance refinement"]
    MMS --> REFINE

    REFINE --> FORMAT["Constrained line grouping<br/>source lines + feature-rich DP + optional XGBoost"]
    FORMAT --> TTML["Word-level TTML<br/>confidence, notes, degraded stages"]
    TTML --> EXT
```

## What the extension does

On song changes, the extension inspects what Spicy Lyrics currently has and chooses a default workflow:

| Spicy Lyrics state | Default workflow |
|---|---|
| No lyrics | Download matching audio, transcribe, align, and render TTML |
| Static or unsynchronized lyrics | Download matching audio, align the supplied lyrics, and render TTML |
| Line-level timings | Refine line timings to word timings and render TTML |
| Word-level timings | Leave the existing lyrics untouched |

The panel also supports all four workflows manually:

- **YouTube Music**: the backend searches YouTube Music with the current Spotify title, artists, album, URI, and duration. It rejects recordings whose duration differs by more than 5% or 8 seconds, whichever tolerance is larger.
- **Transcribe**: upload a local audio file and let Qwen3-ASR produce the transcript.
- **Align lyrics**: upload audio and unsynchronized lyric text.
- **Refine line sync**: upload audio and sentence-level timings to refine them to word-level timing.

Spotify does not expose raw track audio to a Spicetify extension. YouTube Music mode avoids that limitation by downloading a matching recording on the backend. A local file is still useful when the available recording is a live version, remix, radio edit, or otherwise fails the duration check.

The extension polls the backend until the job completes, downloads the TTML, and stores it in Spicy Lyrics' local lyrics storage. It can also keep a local correction queue, but feedback is sent only when the user explicitly opts in.

## Processing pipeline

1. **Audio loading** decodes supported audio formats to the backend's working sample rate.
2. **Lyrics acquisition** uses supplied text or sentence timings. When no lyrics are supplied, audio-only mode uses Qwen3-ASR. Optional authorized lyric-provider lookup is disabled by default.
3. **Word alignment** uses Qwen3-ForcedAligner-0.6B. In audio-only mode, Qwen3-ASR detects the song language automatically and the backend passes that language to every alignment pass. Supplied lyrics are checked against the recording so words that are not sung can be retained and marked instead of silently dropped.
4. **Acoustic refinement** can use vocal separation, MMS_FA cross-check alignment, onset snapping, confidence annotation, and provenance tracking. The default path records degraded stages rather than hiding heuristic output.
5. **Line grouping** first preserves supplied source line breaks when their word counts match. Otherwise, a constrained ranker uses timing gaps, punctuation, display width, lexical boundary cues, and optional learned boundary scores. `TTML_FIXER_FORMATTER_MODE=learned` enables the self-contained online prior, while `TTML_FIXER_FORMATTER_MODE=deterministic` selects the simpler pause-based baseline.
6. **Rendering** is performed by trusted backend code. The formatter cannot change lyric words, drop timings, or emit arbitrary XML. Results include word timings, confidence, provenance, notes, and a `degraded` list when a real model stage was replaced by a fallback.

The Qwen checkpoints are loaded through the official [`qwen-asr`](https://pypi.org/project/qwen-asr/) package. Loading these checkpoints through a generic Transformers speech model class does not map their `thinker.*` tensors correctly.

## Managed model assets

The backend owns these four weight sets and downloads missing assets automatically at startup by default. Downloads are resumable and their state is exposed through `GET /api/models/status`.

| Registry name | Model or asset | Purpose |
|---|---|---|
| `asr` | Qwen3-ASR-1.7B | Transcription when lyrics are not supplied |
| `aligner` | Qwen3-ForcedAligner-0.6B | Primary word-level alignment |
| `mms_fa` | torchaudio MMS_FA | Independent CTC alignment cross-check |
| `demucs` | torchaudio Hybrid Demucs | Vocal stem separation |

Line grouping is entirely local and has no GGUF or llama-server dependency. The
optional learned ranker is a tiny in-process CPU XGBoost model with synthetic
bootstrap examples and online adaptation from supplied source lines. It does
not download training data or model weights.

## GPU and memory behavior

CUDA is recommended for practical processing times, but CPU execution and mock mode remain available. The backend applies a VRAM guard so the display server keeps a reserve while models are loaded:

- `TTML_FIXER_VRAM_RESERVE_MIB` reserves 2048 MiB by default.
- `TTML_FIXER_MODEL_DEVICE=auto` keeps models on CUDA while enough free VRAM remains.
- When free VRAM falls below `TTML_FIXER_MODEL_MIN_FREE_VRAM_MIB` (15 GiB by default), newly loaded models can be placed in system RAM.
- Speech models are loaded through separate stages; line grouping uses CPU-only
  logic and no GPU-resident model.
- `TTML_FIXER_MOCK_MODELS=true` skips real model loading for API and pipeline tests.

The PyTorch source in `backend/pyproject.toml` pins the **CPU-only wheels**:
`torch==2.11.0` and `torchaudio==2.11.0` resolve from the explicit
`pytorch-cpu` index (`https://download.pytorch.org/whl/cpu`, declared under
`[tool.uv.sources]` and pinned in `backend/uv.lock`). The default Linux PyPI
wheels bundle ~25 GB of CUDA runtime libraries the CPU profile never uses, so
the explicit index keeps the image small; every other dependency still comes
from PyPI. A CPU deployment therefore needs no NVIDIA driver, CUDA toolkit, or
GPU. For the shared homelab host, select the named CPU profile in
`backend/.env` (`TTML_FIXER_PROFILE=homelab-cpu`) — it pins CPU/fp32 device
placement, CPU thread budgets, batch size 1, and conservative queue/memory
caps. See [`backend/.env.example`](backend/.env.example) and the "CPU
homelab profile" section of [`backend/README.md`](backend/README.md), and
verify the effective configuration with
`uv run --frozen python -m ttml_fixer.config --json` (secrets redacted).

## Quick start

### Prerequisites

- Python 3.11 or newer (CI runs 3.12; the Docker image is Python 3.11)
- [`uv`](https://docs.astral.sh/uv/)
- [Bun](https://bun.sh/) to build the Spicetify extension
- Spicetify and the Spicy Lyrics extension
- No GPU is required. The `homelab-cpu` profile runs fully on CPU; a CUDA GPU
  is optional and only speeds real model inference on a GPU deployment
- No external formatter executable is required. Line grouping uses the local
  feature-rich DP ranker, optional XGBoost prior, or deterministic pause
  baseline.

### Start the backend

```bash
cd backend
uv sync
uv run uvicorn ttml_fixer.main:app --host 127.0.0.1 --port 8000 --reload
```

The backend installs `yt-dlp`, `ffwrapy`, and `ffmpeg-downloader` as Python dependencies. For YouTube Music mode, it can provision a cached FFmpeg build when `ffmpeg` or `ffprobe` is not already on `PATH`. You do not need to install the `yt-dlp`, `ffmpeg`, or `ffprobe` command-line tools separately.

### Host the backend with Docker Compose

The root [`docker-compose.yml`](docker-compose.yml) builds the same CPU image
for an enqueue-only API and one inference worker. SQLite/spool, result cache,
and model caches use separate named volumes. The host port binds to
`127.0.0.1` by default; no cookie export or API token is needed for local mode.

```bash
cp docker-compose.env.example .env
docker compose config --quiet
docker compose up --build -d
```

For authorized cookie-based YouTube access only, use the optional
`docker-compose.cookies.yml` override and keep `YOUTUBE_COOKIES_FILE` outside
the repository. The secret is mounted read-only to the worker and copied into a
private writable temporary file before yt-dlp uses it. See
[`docs/deployment.md`](docs/deployment.md) and [`docs/security.md`](docs/security.md)
before enabling public access.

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

The API is available on loopback at `http://127.0.0.1:8000` by default.
`TTML_FIXER_PORT` changes the published host port; `TTML_FIXER_BIND_ADDRESS`
can change the host binding only as an explicit deployment choice. The optional
`backend/.env` file is loaded by Compose. Public hosting requires the documented
bearer-token and explicit-origin mode; do not expose the service directly. See
[`docs/deployment.md`](docs/deployment.md) and [`docs/security.md`](docs/security.md).
Compose v2.24 or newer is required for the optional `backend/.env` entry.

The image installs `yt-dlp[default,deno]` from `backend/pyproject.toml` and
`backend/uv.lock`. The `deno` extra supplies the Deno executable and the
`default` extra supplies `yt-dlp-ejs`, so neither needs a separate Compose
service or system package. For cookie or browser-authenticated YouTube
requests, the backend enables Deno and the `ejs:github` remote component. The
packaged solver is present in the image, while yt-dlp may fetch a newer solver
component on first use. The named cache volume persists Deno and yt-dlp caches,
but the host still needs outbound GitHub access for that first remote fetch.

Convenience launchers are also provided:

```bash
./run.sh backend       # macOS, Linux, or Git Bash
```

On Windows, `run.cmd` activates `.venv` and starts the backend on port 8000.

### Optional Nuitka deployment

The Python/Uvicorn backend is still the default and does not require Nuitka.
To build an optional standalone compiled launcher:

```bash
cd backend
uv sync --group nuitka
./build_nuitka.sh
./run_nuitka.sh
```

On Windows, use `build_nuitka.cmd` and `run_nuitka.cmd`. Standalone output is
the default because the Torch, torchaudio, and FFmpeg runtime files (and the
CUDA runtime files on GPU builds) are
easier to diagnose than a onefile bundle. Use `python build_nuitka.py --onefile`
only after validating standalone output on the target machine. Nuitka is an
optional build dependency, not a runtime dependency.

### Build and install the extension

```bash
cd spicy-ttml-sync
bun install
bun run build
```

Copy the generated `ttml-sync.mjs` into the directory returned by `spicetify path userdata` under `Extensions`, then register and apply it:

```bash
spicetify config extensions ttml-sync.mjs
spicetify apply
```

See [`spicy-ttml-sync/README.md`](spicy-ttml-sync/README.md) for the full Spicetify installation, development watch mode, and storage details. The extension's backend URL defaults to `http://127.0.0.1:8000` and can be changed from its settings; a backend running in public-instance mode also needs its bearer token entered there.

## Configuration

The backend reads `TTML_FIXER_*` environment variables at startup, with a few optional stage flags read when a job runs. These are the most useful settings:

Qwen ASR automatically detects the song language for audio-only jobs, and the
forced aligner uses that detected language. No language environment variable is
needed.

| Variable | Default | Purpose |
|---|---:|---|
| `TTML_FIXER_MOCK_MODELS` | `false` | Skip model loading for tests |
| `TTML_FIXER_AUTO_DOWNLOAD` | `true` | Download missing model assets automatically |
| `TTML_FIXER_PROFILE` | `default` | Deployment profile: `default` (GPU-era behavior) or `homelab-cpu` (named CPU profile) |
| `TTML_FIXER_MODEL_DEVICE` | `auto` | Use `auto`, `cuda`, or `cpu` model placement |
| `TTML_FIXER_VRAM_RESERVE_MIB` | `2048` | VRAM reserved for the display server |
| `TTML_FIXER_MODEL_MIN_FREE_VRAM_MIB` | `15360` | Free-VRAM floor for automatic placement |
| `TTML_FIXER_FORMATTER_MODE` | `ranker` | `ranker`, `learned`, or `deterministic` line grouping |
| `TTML_FIXER_FORMATTER_TARGET_WORDS` | `7` | Preferred words per ranked line |
| `TTML_FIXER_FORMATTER_MIN_WORDS` | `3` | Minimum words for non-final ranked lines |
| `TTML_FIXER_FORMATTER_MAX_WORDS` | `10` | Hard maximum words per line |
| `TTML_FIXER_FORMATTER_GAP_MS` | `700` | Timing gap strength threshold |
| `TTML_FIXER_FORMATTER_TARGET_CHARS` | `42` | Preferred approximate display width |
| `TTML_FIXER_FORMATTER_MIN_CHARS` | `16` | Minimum approximate width for non-final lines |
| `TTML_FIXER_FORMATTER_MAX_CHARS` | `60` | Soft maximum approximate display width |
| `TTML_FIXER_KEEP_MODELS_LOADED` | `true` | Keep speech models warm between jobs |
| `TTML_FIXER_PRELOAD_MODELS` | `true` | Warm request-path models during startup |
| `TTML_FIXER_ALIGN_BATCH_MAX_SEGMENTS` | `8` | Maximum sentence segments per forced-alignment batch |
| `TTML_FIXER_ALIGN_BATCH_MAX_SECONDS` | `120` | Maximum combined audio seconds per forced-alignment batch |
| `TTML_FIXER_ENABLE_DOWNLOAD` | `true` | Enable YouTube Music retrieval |
| `TTML_FIXER_YTDLP_COOKIE_FILE` | blank | Absolute path to a Netscape cookie export used by yt-dlp |
| `TTML_FIXER_DURATION_PCT` | `5` | Allowed downloaded-duration mismatch in percent |
| `TTML_FIXER_DURATION_ABS_S` | `8` | Minimum absolute duration tolerance in seconds |
| `TTML_FIXER_SEPARATE_VOCALS` | `true` | Use Hybrid Demucs before alignment |
| `TTML_FIXER_CROSS_ALIGN` | `true` | Use MMS_FA as an alignment cross-check |
| `TTML_FIXER_LYRICS_PROVIDERS` | `false` | Enable authorized lyric-provider lookup when lyrics are absent |
| `TTML_FIXER_LOAD_DOTENV` | unset (loads) | `0`/`false` skips loading `backend/.env` at import, which makes tests and tooling hermetic |

Additional tuning flags for onsets, boundary refinement, beat priors, concurrency, caching, and line grouping are defined in [`backend/src/ttml_fixer/constants.py`](backend/src/ttml_fixer/constants.py). The CPU thread/batch/queue/memory settings of the named `homelab-cpu` profile are defined and validated in [`backend/src/ttml_fixer/config.py`](backend/src/ttml_fixer/config.py) and documented in [`backend/.env.example`](backend/.env.example); `uv run --frozen python -m ttml_fixer.config --json` prints the effective configuration with secrets redacted. The backend-specific model and runtime notes are in [`backend/README.md`](backend/README.md).

Cookie-based YouTube access is optional and only appropriate when the operator
authorized the account/session use. Keep exports outside Git and mount them
read-only into the worker using the documented Compose override; they are not
needed for local startup, tests, or the selftest. Authenticated extraction may
fetch yt-dlp's EJS challenge solver from GitHub on first use. See
[`docs/security.md`](docs/security.md) for network and credential boundaries.

## API

The backend accepts jobs asynchronously. Upload or search endpoints return a job ID, and clients poll `/api/status/{job_id}` until the status becomes `completed` or `failed`.

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness; does not depend on model/worker readiness |
| GET | `/ready` | Processing readiness (worker mode) |
| GET | `/metrics` | Aggregate low-cardinality operational metrics |
| GET | `/api/models/status` | Download state for all four managed model assets |
| POST | `/api/upload` | Multipart upload with `file`, optional `lyrics`, optional JSON `sentences`, and optional `track_context` |
| POST | `/api/sync-from-search` | Search YouTube Music by track metadata, verify duration, and start processing |
| GET | `/api/status/{job_id}` | Job status, TTML result metadata, confidence, provenance, and degraded stages |
| GET | `/api/download/{job_id}` | Download completed TTML (owner-scoped) |
| POST | `/api/cancel/{job_id}` | Cancel/detach this owner's subscription |
| GET | `/api/result-by-recording/{recording_id}` | Owner-scoped recording result lookup |
| POST | `/api/feedback` | Store explicitly opted-in, bounded presentation corrections |

Typical job statuses are `pending`, `downloading`, `transcribing`, `aligning`, `formatting`, `completed`, and `failed`. The `downloading` state is used by the YouTube Music workflow. A completed job can still contain entries in `degraded` when a fallback was used.

## Tests and development

Run the backend test suite with:

```bash
cd backend
uv sync --dev
uv run pytest
```

Or offline, without model downloads (the required validation command, and what
CI runs):

```bash
cd backend
TTML_FIXER_MOCK_MODELS=true TTML_FIXER_AUTO_DOWNLOAD=false TTML_FIXER_PRELOAD_MODELS=false \
  TTML_FIXER_LOAD_DOTENV=0 uv run --frozen pytest -q
uv run --frozen ruff check .
```

`TTML_FIXER_LOAD_DOTENV=0` keeps the suite hermetic: the package loads
`backend/.env` on import by default, and a developer's local overrides (for
example a pinned `TTML_FIXER_MODEL_DEVICE`) must never change test outcomes.

The tests cover API contracts, downloader URL/DNS rejection, token ownership, rate limits, feedback bounds, cache/job recovery, worker fencing, generated audio, lyric identity and reconciliation, alignment reuse, and `eval_v2`. Run the isolated 1,000-request synthetic service scenario with:

```bash
cd backend
uv run --frozen python -m ttml_fixer.selftest --scenario cpu-shared-service --requests 1000
```

It uses temporary state, fake completion, and a child process crash/restart; it is not a real-song accuracy or server-throughput benchmark. The suite fails on any network access, model-stack import, or weight load (see `backend/test_support/`), so a passing run is evidence the tests stayed offline.

Build and statically verify the extension bundle with:

```bash
cd spicy-ttml-sync
bun install
bun run build
node _verify_bundle.mjs
```

For extension development, use `bun run dev` in one terminal and `spicetify watch` in another.

## License

Copyright (C) 2026 The TTML Fixer authors.

Licensed under the GNU Affero General Public License, version 3 only
(`AGPL-3.0-only`); see [`LICENSE`](LICENSE). If you run a modified version of
this service for others over a network, the AGPL requires you to offer those
users the corresponding source.
