FROM python:3.11-slim

WORKDIR /app

# libgomp1 is torch's OpenMP runtime. curl is used by the healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the weights into the image. Downloading them on first request means
# the first customer to send a photograph waits for a 400MB download; baking
# them also means a Hugging Face outage cannot stop a deploy from serving.
ENV HF_HOME=/opt/hf
RUN useradd --create-home --shell /bin/bash app \
    && install -d -o app -g app /opt/hf /app

USER app
RUN python -c "\
from transformers.models.auto.tokenization_auto import TOKENIZER_MAPPING_NAMES as T;\
T.setdefault('siglip', 'SiglipTokenizer');\
from transformers import SiglipModel, SiglipProcessor;\
m='google/siglip-base-patch16-224';\
SiglipModel.from_pretrained(m); SiglipProcessor.from_pretrained(m);\
print('siglip cached')"

COPY imagesearch/config.py /tmp/imagesearch_config.py
RUN PYTHONPATH=/tmp python -c "\
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer;\
from imagesearch_config import TEXT_MODEL, TEXT_MODEL_REVISION, TEXT_RERANK_MODEL, TEXT_RERANK_REVISION;\
AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_MODEL_REVISION);\
AutoModel.from_pretrained(TEXT_MODEL, revision=TEXT_MODEL_REVISION, use_safetensors=True);\
AutoTokenizer.from_pretrained(TEXT_RERANK_MODEL, revision=TEXT_RERANK_REVISION);\
AutoModelForSequenceClassification.from_pretrained(TEXT_RERANK_MODEL, revision=TEXT_RERANK_REVISION, use_safetensors=True);\
print('text model cached')"

ENV HF_HUB_OFFLINE=1

COPY --chown=app:app . .

# One tokenizer serves both text models; stop the build if they ever differ.
RUN python tools/check_shared_tokenizer.py

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8080/health || exit 1

CMD ["python", "-m", "imagesearch.serve"]
