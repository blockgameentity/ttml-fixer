# Nix integration

Push `flake.nix`, `flake.lock` and this file to the upstream repository, then consume it
from the server repo as a flake input. Never run Nix against a non-Git copy of this tree:
untracked runtime files can be copied into the world-readable Nix store. Use a clean
checkout; `.env`, `backend/.env`, `youtube-cookies*.txt`, `**/state/`, `**/spool/`,
`**/results/`, SQLite files, models and media are excluded from the build context and
from the flake source.

## Build

```console
nix run . -- registry.example/ttml-fixer:VERSION   # podman build of backend/Dockerfile
```

This is a networked container build, **not** a reproducible `nix build`: `uv sync` fetches
PyTorch and other wheels at build time, and the base image is a moving tag. The flake
therefore exposes no `packages` image output and no Nix Python package. Publish the image
by digest (or `podman save`/`podman load` into root's store) and pin that in Nix.

The build context is limited to `backend/{Dockerfile,pyproject.toml,uv.lock,src}`.

## Run

The module matches `docker-compose.yml` (CPU/homelab profile): an enqueue-only API plus a
separate inference worker sharing the SQLite job store, spool, result cache and (worker
only) model cache and optional cookies. The image runs as UID 10001, so host directories
are created with that ownership.

```nix
inputs.ttml.url = "github:blockgameentity/ttml-fixer";

# in a NixOS module
imports = [ inputs.ttml.nixosModules.default ];
services.ttmlFixer = {
  enable = true;
  image = "registry.example/ttml-fixer@sha256:REPLACE";
  port = 8000;                    # bound to 127.0.0.1 by default
  environmentFile = "/var/lib/secrets/ttml.env";
  cookieFile = null;              # or /var/lib/secrets/youtube-cookies.txt (worker only)
  profile = "homelab-cpu";
  workerMemoryMax = "24G";
  workerCpuQuota = "800%";
};
```

For a public instance behind a local TLS proxy, `ttml.env` must set
`TTML_FIXER_PUBLIC_INSTANCE=true` and an explicit HTTPS `TTML_FIXER_CORS_ORIGINS`.
The module sets `TTML_FIXER_TRUSTED_PROXY_CIDRS=127.0.0.1/32`; never widen it to
`0.0.0.0/0`. Provision a bearer token before the API starts:

```console
podman exec ttml-fixer-api python -m ttml_fixer.admin \
  --api-token-db /var/lib/ttml-fixer/state/api-tokens.sqlite3 \
  token-provision --owner operator-name
```

The plaintext token is printed once; only its SHA-256 digest is stored. Rotate by
`token-provision`/`token-revoke` with the same global `--api-token-db` argument.

## Persistence and backup

- `/var/lib/ttml-fixer` — SQLite job store, API token DB, spool and worker heartbeat.
  Back it up with the containers stopped; copying a live SQLite DB plus spool can be
  inconsistent. Preserve ownership for UID 10001.
- `/var/cache/ttml-fixer/results` — generated TTML results (rebuildable).
- `/var/cache/ttml-fixer/models` — Hugging Face/Torch/Deno caches (re-downloadable;
  the worker needs outbound GitHub access on first yt-dlp EJS use).

The systemd units run `podman` rootfully; systemd applies the memory and CPU limits, and
`TimeoutStopSec` is forced to 45s to match the compose grace period.

## Verification performed

- `nix flake check --no-build` passes for the app and module.
- The build context is the filtered `backend/{Dockerfile,pyproject.toml,uv.lock,src}`:
  51 files, no `.env`, cookies, SQLite/spool state, `__pycache__` or `*.egg-info`.
- The image was **built** from that context (`docker build`, identical Dockerfile); it
  reports `user=10001:10001`, CMD `uvicorn ttml_fixer.main:app`, and `ttml_fixer`, `torch`,
  `fastapi` import; `python -m ttml_fixer.admin --help` exposes `status`, `migrate`,
  `token-provision`, `token-revoke`, `prune`.
- A live container smoke test with mock models served `GET /health` → `{"status":"ok",
  "execution_mode":"worker"...}` and `/openapi.json` → 200, logging
  "API execution mode: worker (enqueue-only)".
- The module evaluates inside a real `nixosSystem`: correct two containers, loopback port,
  per-container volumes, cookie mounted only into the worker, `MemoryMax` 1G/24G,
  `CPUQuota` 100%/800%, `TimeoutStopSec=45`, tmpfiles ownership 10001.

Not verified: the inference worker actually processing a job (needs a full model download),
real yt-dlp/YouTube cookies, token-authenticated public mode behind Cloudflare/Caddy, and
rootful `podman` execution (this dev box's rootless podman is broken; NixOS provides a
working one).

PyTorch is resolved from the CPU-only index (`[tool.uv.sources]` in `backend/pyproject.toml`),
so no CUDA/triton packages are installed: the built image is **8.5 GB** (was ~28 GB with the
default CUDA wheels) and `torch.__version__ == "2.11.0+cpu"`, `torch.version.cuda is None`,
`torch.cuda.is_available() is False`, with CPU matmul verified. Re-resolve with
`uv lock --upgrade-package torch --upgrade-package torchaudio` after changing that pin.

## limusic with the TTML lyrics integration

The same flake builds [limusic](https://github.com/SimoHypers/limusic) from source with the
`limusic-ttml-sync/` integration applied (word-level lyrics from this backend, auto-sync,
a Settings panel). Details and the maintenance workflow are in
[`limusic-ttml-sync/README.md`](limusic-ttml-sync/README.md); the short version:

```nix
inputs.ttml.url = "github:blockgameentity/ttml-fixer";

imports = [ inputs.ttml.nixosModules.limusic ];
programs.limusic.enable = true;
```

or `nix run .#limusic-ttml`, `packages.<system>.limusic-ttml`, or the overlay
`overlays.limusic` (adds `pkgs.limusic-ttml`). Unlike the backend image above this **is** a
Nix build: the upstream revision pinned in `limusic-ttml-sync/patches/manifest.json` is
fetched by hash, the integration is applied by the repository's own Go tool inside a
derivation (a moved anchor fails the build), and the Cargo and pnpm dependencies are
fixed-output fetched (`limusic-ttml-sync/nix/hashes.json`). `nix flake check` includes a
compile-free `limusic-ttml-patch` check that the hooks still apply to the pinned revision.

Point the app's Settings → TTML Fixer backend URL at `services.ttmlFixer` (default
`http://127.0.0.1:8000`, matching the module's default port; a public instance also needs
its API token there).
