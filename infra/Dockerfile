# One image for the API and the dashboard. The command decides which one runs.
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home app
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_CACHE_DIR=/tmp/uv PATH=/app/.venv/bin:$PATH
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --extra serve --no-install-project && rm -rf /tmp/uv
COPY src ./src
COPY configs ./configs
COPY app ./app
COPY .streamlit ./.streamlit
RUN uv sync --locked --no-dev --extra serve && rm -rf /tmp/uv
ENV ENGINE_DB=/tmp/plans.db
USER app
EXPOSE 8000
CMD ["uvicorn", "engine.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
