FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY data ./data
COPY results ./results
RUN pip install --no-cache-dir .

ENV PORT=8080
CMD ["sh", "-c", "uvicorn llm_cost_optimiser.api:app --host 0.0.0.0 --port ${PORT}"]
