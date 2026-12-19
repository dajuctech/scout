# Scout — container image.
# Uses the official uv base image (Python 3.11 + uv preinstalled).
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

WORKDIR /app

# Compile to bytecode and copy (not symlink) packages into the image layer.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    # keep the embedding model cache on a mounted volume (see docker-compose.yml)
    HF_HOME=/root/.cache/huggingface

# 1) Install dependencies first, from the lockfile, for good layer caching.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# 2) Copy the application code.
COPY . .

# Streamlit serves here; bind to 0.0.0.0 so it's reachable from outside the container.
EXPOSE 8501

CMD ["uv", "run", "--no-sync", "streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]
