# Operations

## Queue and worker behavior

The API acknowledges a job only after durable admission in SQLite and artifact
spooling. In worker execution mode the API does not load inference weights or
execute model code; one separately supervised worker owns the single inference
child. Queue position is advisory, not an ETA. Long waits do not cause the
server to abandon queued work. Polling can use the returned ETag and `304`
response; subscribers may detach/cancel their own request with
`POST /api/cancel/{job_id}`. Cancellation does not stop shared work while
another active subscriber still needs it.

Overload is explicit: per-principal limits return `429`; global queue, disk, or
subscriber capacity returns a safe `503`/`413` response. Use `Retry-After`
where supplied, and retry with exponential backoff and jitter. Do not loop on
`429`/`503` without a bounded retry policy. API disconnects do not cancel
persisted work.

## Health and aggregate metrics

- `GET /health`: liveness only; it remains successful when the worker is
  offline so the API can continue accepting durable queued work.
- `GET /ready`: worker/process readiness; it returns `503` when the worker has
  no fresh safe heartbeat. In public mode it requires a bearer token.
- `GET /metrics`: bounded aggregate JSON for queue depth/oldest age, job/work
  state counts, cache entries, spool use/reservations, effective CPU/thread
  settings, worker memory/disk health and child-restart count, process-local
  request/cache/rejection counters, and fixed stage-duration histograms.

Metrics contain no owner, job, recording, URL, lyric, cookie, or token labels.
Process-local counters/histograms reset on process restart; durable queue/store
counts do not. The endpoint is intended for a local collector or authenticated
operator, not an unauthenticated public dashboard. Do not infer requests per
second or songs/hour from synthetic tests or these counters.

## Routine checks

```bash
docker compose ps
docker compose logs --tail=100 api worker
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/ready
# Keep metrics local or use an authenticated request in public mode:
curl http://127.0.0.1:8000/metrics
```

If readiness is down but liveness is up, inspect worker logs, free disk, the
worker heartbeat and the effective CPU profile. Do not start a second worker on
the same state volume; the worker ownership lock is single-host. A stale worker
lease is fenced and recovered by the next healthy worker startup. The
`worker-state.json` document contains only bounded health state and is not a
replacement for SQLite.

Use `uv run --frozen python -m ttml_fixer.config --json` to inspect effective
non-secret settings before changing queue, CPU, memory, or disk caps. For a
synthetic infrastructure check that creates its own temporary state and
processes, run:

```bash
cd backend
uv run --frozen python -m ttml_fixer.selftest \
  --scenario cpu-shared-service --requests 1000
```

The command emits one strict JSON report and removes its temporary directory.
It exercises 1,000+ synthetic admissions, duplicates, overload, three
principals, cancellation, API process restart/polling, worker death/lease
recovery, fairness, terminal accounting, and a disk-cap rejection. It uses no
real audio, provider, credentials, or model and makes no capacity or accuracy
claim.

## Licensing and upstream obligations

The repository code is licensed under AGPL-3.0-only (see `LICENSE`). Verify the
license and notice obligations of every dependency and any redistributed
binary/image against the locked dependency metadata and upstream license files.
The project license does not relicense pretrained weights, media, provider
services, cookies, or user-supplied content. Check each model's current model
card/license and intended-use terms (including Qwen ASR/aligner, torchaudio MMS,
and Demucs) before downloading, hosting, or redistributing those weights.
Check YouTube/yt-dlp provider terms and local law before acquiring media; only
use cookies and source access that the operator is authorized to use. This is
an operational checklist, not legal advice or a claim that an LLM has granted
missing rights.
