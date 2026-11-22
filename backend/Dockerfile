# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    HF_HOME=/var/cache/ttml-fixer/huggingface \
    TORCH_HOME=/var/cache/ttml-fixer/torch \
    XDG_CACHE_HOME=/var/cache/ttml-fixer \
    DENO_DIR=/var/cache/ttml-fixer/deno \
    TTML_FIXER_RESULT_CACHE_DIR=/var/cache/ttml-fixer/results \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app/backend

# ffmpeg/ffprobe are used by the YouTube download path. libgomp is required by
# the CPU XGBoost wheel used by the optional learned formatter.
RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        ca-certificates \
        ffmpeg \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install third-party dependencies before copying the source so source edits
# do not invalidate the expensive dependency layer.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# The yt-dlp default and deno extras install the EJS solver package and the
# platform-specific Deno executable into /opt/venv. Fail at build time rather
# than discovering a missing challenge solver only during a YouTube request.
RUN deno --version \
    && yt-dlp --version \
    && python -c "import yt_dlp_ejs; print('yt-dlp EJS solver package available')"

COPY src ./src
RUN mkdir -p \
        /var/cache/ttml-fixer/models \
        /var/cache/ttml-fixer/results \
        /var/lib/ttml-fixer/state \
        /home/ttml-fixer \
    && groupadd --system --gid 10001 ttml-fixer \
    && useradd --system --uid 10001 --gid 10001 \
        --home-dir /home/ttml-fixer --shell /usr/sbin/nologin ttml-fixer \
    && chown -R 10001:10001 /var/cache/ttml-fixer /var/lib/ttml-fixer /home/ttml-fixer

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

EXPOSE 8000

USER 10001:10001

CMD ["uvicorn", "ttml_fixer.main:app", "--host", "0.0.0.0", "--port", "8000"]
