FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Install the pinned runtime dependencies first to improve build-cache reuse.
COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

# Copy the application and its default configuration/data into the image.
COPY src/ ./src/
COPY configs/ ./configs/
COPY data/ ./data/

RUN mkdir -p models reports outputs

# Default command serves the sample app requests. Compose overrides this for
# the train and parity jobs.
CMD ["python", "-m", "karnameh_price.serve", "--model", "models/price_pipeline.joblib", "--input", "data/app_requests.jsonl", "--output", "outputs/answers.jsonl"]
