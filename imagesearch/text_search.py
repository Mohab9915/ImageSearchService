"""Live catalogue matching and a multilingual retrieval fallback."""
from __future__ import annotations

import hashlib
import html
import logging
import re
import unicodedata
from typing import Any

import httpx

from imagesearch import indexer, qdrant, tenants, text_embedding
from imagesearch.catalog import CatalogClient
from imagesearch.config import TEXT_MIN_SIMILARITY, TEXT_MODEL_REVISION

logger = logging.getLogger(__name__)

# Bump when document serialization changes enough to require a backfill.
TEXT_INDEX_VERSION = 1
_ARABIC_FORMS = str.maketrans("أإآٱى", "ااااي")


def collection_name(ai_tenant_id: str) -> str:
    tenant_key = hashlib.sha256(ai_tenant_id.encode()).hexdigest()[:32]
    return f"tenant_text_v{TEXT_INDEX_VERSION}_{TEXT_MODEL_REVISION[:12]}_{tenant_key}"


def _words(value: str) -> list[str]:
    value = unicodedata.normalize("NFKC", value).casefold().translate(_ARABIC_FORMS)
    value = "".join(c for c in value if c != "ـ" and unicodedata.category(c) != "Mn")
    return re.findall(r"[^\W_]+", value)


def _plain(value: Any, limit: int = 500) -> str:
    if not isinstance(value, str):
        return ""
    value = re.sub(r"<[^>]*>", " ", html.unescape(value[:limit * 4]))
    return " ".join(value.split())[:limit]


def product_payload(product: dict, tenant: tenants.Tenant, *, locale: str | None = None) -> dict:
    image_url = next(iter(indexer.image_url_candidates(product)), "")
    payload = indexer.build_product_payload(
        product, indexer._product_sku(product), image_url,
        tenant.ai_tenant_id, tenant.page_id, tenant.currency, locale or tenant.locale,
    )
    payload.pop("raw_product", None)
    payload.pop("description", None)
    name = _plain(payload["title"]) or _plain(product.get("name") or product.get("title"))
    payload["name"] = payload["title"] = name
    return payload


def product_document(product: dict, title: str) -> str:
    translations = product.get("translations")
    rows = [product]
    if isinstance(translations, dict):
        rows.extend(row for row in translations.values() if isinstance(row, dict))
    elif isinstance(translations, list):
        rows.extend(row for row in translations if isinstance(row, dict))

    categories = product.get("categories") or product.get("category") or []
    if not isinstance(categories, list):
        categories = [categories]
    names = [(c.get("name") or c.get("title")) if isinstance(c, dict) else c for c in categories]
    fields = [title]
    fields.extend(_plain(row.get("name") or row.get("title")) for row in rows)
    fields.extend(_plain(name) for name in names)
    fields.extend(_plain(row.get("short_description") or row.get("description"), 700) for row in rows)
    return "\n".join(dict.fromkeys(field for field in fields if field))[:2400]


def _title_matches(
    tenant: tenants.Tenant, phrase: str, limit: int, threshold: float, locale: str | None,
) -> list[dict]:
    if not tenant.laravel_base_url:
        return []
    client = CatalogClient(tenant.laravel_base_url, tenant.laravel_token, tenant.ai_tenant_id)
    try:
        products = client.search_products(phrase, limit=min(100, max(12, limit * 2)), locale=locale)
    except (httpx.HTTPError, ValueError, TypeError) as error:
        logger.warning("Title lookup for %s failed (%s)", tenant.ai_tenant_id, type(error).__name__)
        return []

    query_words = _words(phrase)
    required_words = set(query_words)
    hits = []
    for product in products:
        if not isinstance(product, dict) or product.get("id") is None:
            continue
        payload = product_payload(product, tenant, locale=locale)
        title_words = _words(payload["title"])
        # Some catalogue versions ignore unknown filters. Verify matching
        # tokens locally before accepting the catalogue's candidate list.
        if not required_words.issubset(title_words):
            continue
        score = 1.0 if title_words == query_words else 0.95
        if score >= threshold:
            starts_with_query = title_words[:len(query_words)] == query_words
            hits.append((score, starts_with_query, {"payload": payload, "score": score}))
    hits.sort(key=lambda hit: (hit[0], hit[1]), reverse=True)
    return [hit for _, _, hit in hits[:limit]]


def search(
    ai_tenant_id: str, phrase: str, limit: int, threshold: float, *, locale: str | None = None,
) -> tuple[str | None, list[dict]]:
    tenant = tenants.lookup(ai_tenant_id, strict=True)
    if tenant is not None and not tenant.is_active:
        return None, []

    base = qdrant.base_collection_name(ai_tenant_id)
    if not _words(phrase):
        return (base if tenant else None), []

    if tenant is not None:
        locale = (locale or "").strip()
        if not locale and any(unicodedata.name(c, "").startswith("ARABIC LETTER") for c in phrase):
            locale = "ar"
        locale = locale or tenant.locale
        if locale and locale.replace("_", "-").split("-", 1)[0].lower() == "ar":
            locale = "ar"
        hits = _title_matches(tenant, phrase, limit, threshold, locale)
        if hits:
            original = tenants.collection_on_page(tenant.page_id) if tenant.page_id else None
            return original or base, hits
    elif qdrant.collection_info(base, timeout=3.0, strict=True) is None:
        return None, []

    index = collection_name(ai_tenant_id)
    if qdrant.collection_info(index, timeout=3.0, strict=True) is None:
        return base, []

    try:
        vector, = text_embedding.embed([phrase], query=True)
    except Exception as error:
        raise RuntimeError(f"Text query embedding failed ({type(error).__name__})") from error
    hits = qdrant.search(index, vector, limit, max(TEXT_MIN_SIMILARITY, threshold), timeout=4.0, strict=True)
    return index, hits
