"""Multilingual retrieval embeddings, independent of the image model."""
from __future__ import annotations

import logging
from threading import Lock

from imagesearch.config import (
    TEXT_MODEL, TEXT_MODEL_REVISION, TEXT_RERANK_MODEL, TEXT_RERANK_REVISION, TEXT_VECTOR_SIZE,
)

_model_and_tokenizer = None
_ranker_and_tokenizer = None
_tokenizer = None
_load_lock = Lock()
_inference_lock = Lock()
logger = logging.getLogger(__name__)


def is_loaded() -> bool:
    return _model_and_tokenizer is not None


def warmup_model() -> None:
    try:
        embed(["test product"], query=True)
    except Exception as error:
        logger.error("Text model warmup failed (%s)", type(error).__name__)


def _shared_tokenizer():
    """The one tokenizer both text models use. Call with `_load_lock` held.

    Both checkpoints ship the same 250,000-word XLM-R vocabulary and, once
    loaded, tokenize identically. Each copy holds about 350MB per process, so
    the second one is pure waste. `tools/check_shared_tokenizer.py` runs in
    the image build and fails it if the two ever stop matching.
    """
    global _tokenizer
    if _tokenizer is None:
        from transformers import AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_MODEL_REVISION)
    return _tokenizer


def get_model():
    global _model_and_tokenizer
    with _load_lock:
        if _model_and_tokenizer is None:
            from transformers import AutoModel

            tokenizer = _shared_tokenizer()
            model = AutoModel.from_pretrained(
                TEXT_MODEL, revision=TEXT_MODEL_REVISION, use_safetensors=True,
            ).eval()
            if model.config.hidden_size != TEXT_VECTOR_SIZE:
                raise RuntimeError("Text model dimension does not match the text index")
            _model_and_tokenizer = model, tokenizer
        return _model_and_tokenizer


def get_ranker():
    global _ranker_and_tokenizer
    with _load_lock:
        if _ranker_and_tokenizer is None:
            from transformers import AutoModelForSequenceClassification

            tokenizer = _shared_tokenizer()
            model = AutoModelForSequenceClassification.from_pretrained(
                TEXT_RERANK_MODEL, revision=TEXT_RERANK_REVISION, use_safetensors=True,
            ).eval()
            _ranker_and_tokenizer = model, tokenizer
        return _ranker_and_tokenizer


def rank(phrase: str, documents: list[str]) -> list[float]:
    if not documents:
        return []
    import torch

    model, tokenizer = get_ranker()
    scores = []
    with _inference_lock, torch.inference_mode():
        for start in range(0, len(documents), 16):
            batch = documents[start:start + 16]
            inputs = tokenizer(
                [phrase] * len(batch), batch,
                padding=True, truncation=True, max_length=256, return_tensors="pt",
            )
            logits = model(**inputs).logits.squeeze(-1)
            if logits.shape != (len(batch),) or not torch.isfinite(logits).all():
                raise RuntimeError("Text reranker returned invalid scores")
            scores.extend(logits.sigmoid().tolist())
    return scores


def embed(texts: list[str], *, query: bool = False) -> list[list[float]]:
    if not texts:
        return []
    if any(not value.strip() for value in texts):
        raise ValueError("Text embeddings require non-empty input")

    import torch
    import torch.nn.functional as F

    model, tokenizer = get_model()
    prefix = "query: " if query else "passage: "
    with _inference_lock, torch.inference_mode():
        inputs = tokenizer(
            [prefix + value for value in texts],
            padding=True, truncation=True, max_length=512, return_tensors="pt",
        )
        mask = inputs["attention_mask"].unsqueeze(-1).bool()
        states = model(**inputs).last_hidden_state
        pooled = states.float().masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)
        vectors = F.normalize(pooled, p=2, dim=1)
        if (vectors.shape != (len(texts), TEXT_VECTOR_SIZE)
                or not torch.isfinite(vectors).all()
                or not (vectors.norm(dim=1) > 0.99).all()):
            raise RuntimeError("Text model returned invalid embeddings")
        return vectors.tolist()
