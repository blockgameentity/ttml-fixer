# Security and public-instance mode

TTML Fixer is local-first. The development scripts and default Compose port bind
only to `127.0.0.1`; the API is not a public service unless an operator
explicitly publishes it. Do not expose the backend directly to the Internet.
Use a maintained TLS reverse proxy and firewall, and do not automate router or
firewall changes.

## Authentication and ownership

`TTML_FIXER_PUBLIC_INSTANCE=true` enables bearer authentication and is validated
at API startup. Startup fails unless all of the following are true:

- `TTML_FIXER_API_TOKEN_DB` points to a file-backed token database;
- the database contains at least one active token;
- `TTML_FIXER_CORS_ORIGINS` is an explicit comma-separated list of HTTPS or
  browser-extension origins (wildcards, `null`, HTTP, and URL paths are
  rejected); and
- any `TTML_FIXER_TRUSTED_PROXY_CIDRS` values parse as IP networks.

Provision a token with the noninteractive command described in
[`deployment.md`](deployment.md). Tokens are high-entropy random values; only
SHA-256 digests are stored. The plaintext is emitted once at provisioning and
cannot be recovered. Revoke by token ID. Send a token only in
`Authorization: Bearer …`; query strings, cookies, extension bundles, logs,
and screenshots are not credential stores.

The authenticated token owner replaces any client-supplied principal header.
Job/status/download/cancel and recording-result lookup are owner-scoped. CORS
is not authentication: public mode requires a bearer token even for an
otherwise allowed origin. Credentialed CORS is disabled. Because the API uses
explicit authorization headers rather than ambient cookies, a third-party web
page cannot silently attach a stored bearer token as a browser cookie.

`GET /health` is a liveness endpoint and intentionally does not require a token.
In public mode it answers with `{"status": "ok"}` only: worker memory, disk,
and stage-timing detail is served by the authenticated `/metrics` and `/ready`
endpoints so an unauthenticated caller cannot profile the host. `/ready`,
`/metrics`, and all API operations are protected in public mode.

## Reverse proxies and forwarded addresses

TLS termination belongs at the reverse proxy. Set
`TTML_FIXER_TRUSTED_PROXY_CIDRS` only to the directly connected proxy address or
network. The application ignores `X-Forwarded-For` from any other peer and
walks the forwarded chain from the trusted side. Do not use `0.0.0.0/0` or
trust a client-controlled proxy header. Rate limits are keyed by authenticated
principal; anonymous local requests share a bounded anonymous bucket.

Keep the published host port on loopback and let the local proxy connect to it
when possible. If proxy networking requires a non-loopback bind, make that an
explicit deployment decision, enable public mode first, and bind firewall rules
to the proxy path. The application is not a substitute for a network firewall.

## Requests, feedback, and downloader boundary

Submissions, polls, downloads, feedback, cancellation, and result lookups have
separate durable per-principal fixed-window limits. Feedback requires explicit
opt-in and is bounded by JSON depth/node/record limits, an in-memory record cap,
and a JSONL file-size cap. Feedback files are created with owner-only POSIX
permissions where supported. Do not include secrets, cookies, or unnecessary
personal data in feedback.

Search requests accept track metadata, not arbitrary download URLs. Candidate
media URLs must use HTTPS on supported YouTube video hosts and video paths;
`file:`, private-host, user-info, insecure, nonstandard-port, playlist, and
YouTube redirect-endpoint URLs are rejected. The initial YouTube hostname is
resolved and non-global, private, loopback, and reserved addresses are
rejected. yt-dlp necessarily follows provider-controlled redirects and fetches
media from provider CDNs; operators hosting a public service must additionally
apply an outbound firewall/proxy allowlist appropriate to their authorized
YouTube/Google provider flow. Never allow arbitrary user URLs or shell fragments
to reach yt-dlp.

yt-dlp also enables the `ejs:github` remote component, so a first authenticated
extraction may fetch and run the EJS challenge solver from GitHub (through the
bundled Deno runtime). That is a third-party execution path in the download
boundary: it is confined to the worker, the bundled solver is used when the
remote fetch is unavailable, and operators should allow only the GitHub host
it needs if they run an outbound allowlist.

Cookie exports are optional and are never required for local startup or tests.
When authorized access requires one, mount it read-only only into the worker,
keep it outside Git, and use the isolated Compose override. The worker stages a
private writable copy because yt-dlp may update its cookie jar.

## Safe diagnostics and incident response

`/metrics` returns only aggregate queue/store/storage counters, fixed-name
process-local counters/histograms, effective non-secret CPU settings, and a
small worker health summary. It does not include owner/job IDs, lyrics, source
URLs, cookies, or tokens. Counters reset when their process restarts. Access
`/metrics` only through authenticated public mode or loopback-local access.

Keep state/model/result volumes private, limit who can run the admin CLI, revoke
exposed tokens promptly, and back up SQLite only with the supported stop or
SQLite backup procedure. Do not share `state/`, spool files, result caches,
worker state, logs containing request errors, or cookie files when reporting a
bug.
