# Setwall self-host image: one process, SQLite and the file cache on a volume,
# no browser. Mount a volume at /data and pass keys with --env-file.
# ffmpeg is the only system dependency (keyframes); no Chromium binary is
# installed: ingest is HTTP-first and the browser fallback is local-only.
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY README.md ./
RUN uv sync --frozen --no-dev

# All persistent data on the mounted volume; env-driven paths from storage.py.
ENV SETWALL_TRANSPORT=streamable-http \
    HOST=0.0.0.0 \
    PORT=8000 \
    DATABASE_PATH=/data/setwall.sqlite \
    SETWALL_DATA_DIR=/data \
    GENERATED_ASSETS_DIR=/data/generated

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "python", "-m", "setwall"]
