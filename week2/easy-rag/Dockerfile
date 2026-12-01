FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /bin/uv
COPY pyproject.toml uv.lock ./
COPY vendor/collections-manager ./vendor/collections-manager
RUN uv sync --locked --no-dev && install -d -o 65534 -g 65534 -m 0750 /app/data
COPY app ./app
USER 65534:65534
EXPOSE 8000

CMD ["/app/.venv/bin/python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
