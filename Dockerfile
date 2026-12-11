FROM python:3.12-slim

WORKDIR /app

COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir torch==2.9.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r api/requirements.txt

# Bake all three archetypes into the image: no runtime HF downloads.
# Load through transformers so only the PyTorch weights + tokenizers
# are fetched (a full snapshot_download also pulls TF/Flax/ONNX
# copies and blows past Railway's 8 GiB layer limit).
ENV HF_HOME=/app/hf-cache
RUN python - <<'EOF'
from transformers import pipeline
pipeline("fill-mask", model="bert-base-uncased")
pipeline("text-generation", model="gpt2")
pipeline("summarization", model="t5-small")
EOF

COPY src/ src/
COPY api/ api/

ENV PYTHONUNBUFFERED=1
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}
