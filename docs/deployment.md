# Deployment

## Local Python workflow

The simplest local development workflow remains one in-process API bound to
loopback:

```bash
cd backend
uv sync --frozen --dev
TTML_FIXER_MOCK_MODELS=true TTML_FIXER_AUTO_DOWNLOAD=false TTML_FIXER_PRELOAD_MODELS=false \
  uv run uvicorn ttml_fixer.main:app --host 127.0.0.1 --port 8000 --reload
```

For actual inference, use the CPU profile and allow model assets to be fetched
from their upstream model registries. Model downloading is not part of the
offline test/selftest workflow. `/health` is liveness; `/ready` reports whether
the selected execution path can process work.

## Single-host Docker Compose

The default Compose file runs exactly one enqueue-only API and one inference
worker. Both use the same durable SQLite/spool volume; results and model caches
are separate volumes. The image runs as an unprivileged `ttml-fixer` user. The
API has a small CPU/memory limit; the one worker is bounded to eight CPUs and
24 GiB, and the application profile further clamps threads and queue/storage
limits. Do not scale the worker service beyond one instance: the SQLite worker
lock is deliberately single-host/single-worker.

```bash
cp docker-compose.env.example .env
docker compose config --quiet
docker compose up --build -d
docker compose ps
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
```

The host port defaults to `127.0.0.1:8000`. The base template does not mount
cookies, require API tokens, expose a public port, or start model downloads at
API startup. Model downloads occur only in the worker when real inference first
needs the assets. Data lives in the named `ttml-fixer-state`,
`ttml-fixer-results`, and `ttml-fixer-models` volumes.

## Public hosting behind TLS

Public access is opt-in and requires an operator-managed TLS reverse proxy,
firewall rules, and API tokens. Never set a public bind address before the API
has a token database with at least one active owner token.

1. Choose an explicit origin list. Set these values in `backend/.env` (do not
   put any bearer token there):

   ```dotenv
   TTML_FIXER_PUBLIC_INSTANCE=true
   TTML_FIXER_API_TOKEN_DB=/var/lib/ttml-fixer/state/api-tokens.sqlite3
   TTML_FIXER_CORS_ORIGINS=https://your-approved-origin.example
   # Set only to the proxy's directly connected address/network.
   TTML_FIXER_TRUSTED_PROXY_CIDRS=127.0.0.1/32,::1/128
   ```

2. Provision a token before starting the API. For Compose, with the default
   token DB path:

   ```bash
   docker compose run --rm --no-deps --entrypoint python api \
     -m ttml_fixer.admin --api-token-db \
     /var/lib/ttml-fixer/state/api-tokens.sqlite3 \
     token-provision --owner operator-name
   ```

   Save the one-time `token` output in a secret manager and send it in an
   `Authorization: Bearer …` header. Never place it in a URL, cookie, image,
   compose file, environment file, or extension bundle. Revoke with
   `token-revoke --token-id TOKEN_ID` using the same global DB argument.

3. Start the services and keep the host port on loopback when the proxy is on
   the same machine. If container/proxy topology requires another bind address,
   set `TTML_FIXER_BIND_ADDRESS` explicitly and narrow the firewall to the
   reverse proxy. Inspect the actual source address seen by the API before
   setting trusted proxy CIDRs; never trust all sources.

4. Verify `/health` and authenticated `/ready`, then verify an unauthenticated
   API request receives `401`. Do not use CORS as a substitute for a token or
   TLS. Do not configure ambient cookie authentication.

The application refuses public startup if CORS is wildcard/missing, token
storage is missing, no active token exists, or trusted-proxy CIDRs are invalid.
The app is a backend API, not a complete multi-tenant web UI or TLS terminator.
See [`security.md`](security.md) for the trust boundaries.

## Optional authorized cookies

The normal Compose template needs no cookie export. If source access is
authorized and YouTube requires account cookies, mount them only into the
worker with the optional override:

```bash
YOUTUBE_COOKIES_FILE=/private/path/youtube-cookies.txt \
  docker compose -f docker-compose.yml -f docker-compose.cookies.yml up --build -d
```

The file remains outside the image and repository and is mounted read-only.
The worker stages a private temporary copy for yt-dlp. Cookie-based access does
not grant rights to download or redistribute media; check provider terms and
applicable law. Do not provide user cookies to the test/selftest scenario.

## Configuration rendering and state backup

Validate the no-secret template before deploying:

```bash
docker compose config --quiet
```

For a consistent backup, stop both services before copying the SQLite state and
spool volume, or use a SQLite-aware backup tool while the service is live. Keep
model caches separate from job/result state so cache cleanup cannot delete
accepted work. Treat all three volumes as private operational data. Avoid
manual database edits; use the admin/worker maintenance commands instead.
