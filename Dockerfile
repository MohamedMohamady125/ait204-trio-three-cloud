FROM python:3.12-slim

WORKDIR /app

COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir torch==2.9.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r api/requirements.txt

# Bake all three archetypes into the image: no runtime HF downloads.
ENV HF_HOME=/app/hf-cache
RUN python -c "from huggingface_hub import snapshot_download as d; \
    d('bert-base-uncased'); d('gpt2'); d('t5-small')"

COPY src/ src/
COPY api/ api/

ENV PYTHONUNBUFFERED=1
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}
