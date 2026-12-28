"""Live title matching, multilingual category retrieval, and product reranking."""
from __future__ import annotations

import hashlib
import html
import logging
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from time import monotonic
from typing import Any

import httpx

from imagesearch import indexer, qdrant, tenants, text_embedding, text_lexicon, text_query, text_requirements
from imagesearch.catalog import CatalogClient
from imagesearch.config import TEXT_MIN_SIMILARITY, TEXT_MODEL_REVISION

logger = logging.getLogger(__name__)

# Bump when document serialization changes enough to require a backfill.
TEXT_INDEX_VERSION = 1
_catalogue_requests = ThreadPoolExecutor(max_workers=12, thread_name_prefix="text-catalogue")


def collection_name(ai_tenant_id: str) -> str:
    tenant_key = hashlib.sha256(ai_tenant_id.encode()).hexdigest()[:32]
    return f"tenant_text_v{TEXT_INDEX_VERSION}_{TEXT_MODEL_REVISION[:12]}_{tenant_key}"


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


def product_categories(product: dict) -> list[str]:
    categories = product.get("categories") or product.get("category") or []
    if not isinstance(categories, list):
        categories = [categories]
    return list(dict.fromkeys(
        name for category in categories
        if (name := _plain((category.get("name") or category.get("title")) if isinstance(category, dict) else category))
    ))


def product_document(product: dict, title: str) -> str:
    translations = product.get("translations")
    rows = [product]
    if isinstance(translations, dict):
        rows.extend(row for row in translations.values() if isinstance(row, dict))
    elif isinstance(translations, list):
        rows.extend(row for row in translations if isinstance(row, dict))

    fields = [title]
    fields.extend(_plain(row.get("name") or row.get("title")) for row in rows)
    fields.extend(product_categories(product))
    for row in rows:
        fields.extend((_plain(row.get("short_description"), 250), _plain(row.get("description"), 700)))
    return "\n".join(dict.fromkeys(field for field in fields if field))[:2400]


def _candidate_payload(product: dict, tenant: tenants.Tenant, locale: str | None) -> dict:
    payload = product_payload(product, tenant, locale=locale)
    payload["text_document"] = product_document(product, payload["title"])
    payload["text_categories"] = product_categories(product)
    payload["text_catalogue_title"] = _plain(product.get("name") or product.get("title"))
    return payload


def _title_matches(
    tenant: tenants.Tenant, phrase: str, limit: int, threshold: float, locale: str | None,
    requirements: text_requirements.Requirements | None = None,
) -> list[dict]:
    if not tenant.laravel_base_url:
        return []
    client = CatalogClient(tenant.laravel_base_url, tenant.laravel_token, tenant.ai_tenant_id)
    spellings = dict.fromkeys((phrase, text_query.with_taa(phrase), re.sub(r"ة\b", "ه", phrase)))
    jobs = [
        (language, _catalogue_requests.submit(
            client.search_products, spelling, limit=min(100, max(12, limit * 2)), locale=language,
        ))
        for spelling in spellings
        for language in dict.fromkeys((locale, "ar", "en")) if language
    ]
    build = _candidate_payload if requirements else product_payload
    payloads = []
    for language, job in jobs:
        try:
            payloads.extend(
                build(product, tenant, locale=language)
                for product in job.result()
                if isinstance(product, dict) and product.get("id") is not None
            )
        except (httpx.HTTPError, ValueError, TypeError) as error:
            logger.warning("Title lookup for %s failed (%s)", tenant.ai_tenant_id, type(error).__name__)
    return _verified_titles(payloads, phrase, limit, threshold, requirements)


def _verified_titles(
    payloads: list[dict], phrase: str, limit: int, threshold: float,
    requirements: text_requirements.Requirements | None = None,
) -> list[dict]:
    query_words = text_query.words(phrase.replace("ة", "ه"))
    required_words = set(query_words)
    sizes = text_query.screen_sizes(phrase)
    hits = []
    for payload in payloads:
        if requirements and not requirements.matches(payload):
            continue
        title_words = text_query.words(payload["title"].replace("ة", "ه"))
        known_sizes = text_query.screen_sizes(payload["title"]) if sizes else set()
        # Some catalogue versions ignore unknown filters. Verify matching
        # tokens locally before accepting the catalogue's candidate list.
        verified_single_type = requirements is not None and requirements.type_only and len(query_words) == 1
        if not verified_single_type and not required_words.issubset(title_words):
            continue
        if known_sizes and sizes.isdisjoint(known_sizes):
            continue
        score = 1.0 if title_words == query_words else 0.95
        if score >= threshold:
            starts_with_query = title_words[:len(query_words)] == query_words
            hits.append((score, starts_with_query, {"payload": payload, "score": score}))
    hits.sort(key=lambda hit: (hit[0], hit[1]), reverse=True)
    return _unique_products([hit for _, _, hit in hits])[:limit]


def _unique_products(hits: list[dict]) -> list[dict]:
    unique = {}
    for hit in hits:
        unique.setdefault(str(hit["payload"].get("product_id")), hit)
    return list(unique.values())


def _indexed_title_matches(
    index: str, phrase: str, limit: int, threshold: float,
    requirements: text_requirements.Requirements | None = None,
) -> list[dict]:
    try:
        matches = text_lexicon.matches(index, phrase, max(50, limit))
    except RuntimeError as error:
        logger.warning("Indexed title lookup on %s failed (%s)", index, error)
        return []
    sizes = text_query.screen_sizes(phrase)
    hits = []
    for score, payload in matches:
        known_sizes = text_query.screen_sizes(payload["title"]) if sizes else set()
        if score < threshold or (known_sizes and sizes.isdisjoint(known_sizes)):
            continue
        if requirements and not requirements.matches(payload):
            continue
        hits.append({"payload": payload, "score": score})
    return hits[:limit]


@lru_cache(maxsize=128)
def _category_vectors(
    base_url: str, token: str, tenant_id: str, refresh_period: int,
) -> tuple[tuple[int, str, list[float]], ...]:
    client = CatalogClient(base_url, token, tenant_id)
    rows = [row for row in client.search_categories() if isinstance(row, dict)]
    has_hierarchy = any(row.get("parent_id") is not None for row in rows)
    categories = {
        row["id"]: name
        for row in rows
        if type(row.get("id")) is int and (not has_hierarchy or row.get("parent_id") is not None)
        and (name := _plain(row.get("name")))
    }
    return tuple(
        (category_id, name, vector)
        for (category_id, name), vector in zip(categories.items(), text_embedding.embed(list(categories.values())))
    )


def _similarity(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _catalogue_candidates(
    tenant: tenants.Tenant, phrase: str, alias: str, vector: list[float], limit: int, locale: str | None,
    requirements: text_requirements.Requirements | None = None,
) -> list[dict]:
    if not tenant.laravel_base_url:
        return []
    client = CatalogClient(tenant.laravel_base_url, tenant.laravel_token, tenant.ai_tenant_id)
    candidate_limit = max(32 if requirements else 24, limit)
    terms = list(dict.fromkeys(
        word for word in re.findall(r"[^\W_]+", f"{alias} {phrase}") if len(word) >= 3
    ))[:4]
    if alias != phrase:
        terms.insert(0, alias)
    alias_terms = set(re.findall(r"[^\W_]+", alias)) | {alias}
    lookups = [
        (term, "ar" if alias != phrase and term in alias_terms else locale)
        for term in terms
    ]
    if requirements:
        anchors = sorted(requirements.anchors, key=lambda anchor: anchor[1] != locale)
        lookups = [*requirements.apparel_terms, *anchors, *lookups]
    jobs = [
        _catalogue_requests.submit(client.search_products, term, limit=candidate_limit, locale=language)
        for term, language in dict.fromkeys(lookups)
    ]
    try:
        categories = _category_vectors(
            client.base_url, client.api_token, tenant.ai_tenant_id, int(monotonic() // 300),
        )
    except (httpx.HTTPError, ValueError, TypeError) as error:
        logger.warning("Category lookup for %s failed (%s)", tenant.ai_tenant_id, type(error).__name__)
        categories = ()
    ranked = sorted(
        ((_similarity(vector, embedding), category_id, name) for category_id, name, embedding in categories),
        reverse=True,
    )
    selected = {
        category_id for score, category_id, _ in ranked[:2]
        if score >= max(TEXT_MIN_SIMILARITY, ranked[0][0] - 0.02)
    }
    alias_words = set(text_query.words(alias))
    selected.update(category_id for _, category_id, name in ranked if set(text_query.words(name)) == alias_words)
    for category_id in sorted(selected):
        jobs.append(_catalogue_requests.submit(
            client.search_products, "", category_id=category_id, limit=candidate_limit, locale=locale,
        ))
    products = {}
    for job in jobs:
        try:
            for product in job.result():
                if isinstance(product, dict) and product.get("id") is not None:
                    products.setdefault(product["id"], product)
        except (httpx.HTTPError, ValueError, TypeError) as error:
            logger.warning("Candidate lookup for %s failed (%s)", tenant.ai_tenant_id, type(error).__name__)
    return [{"payload": _candidate_payload(product, tenant, locale)} for product in products.values()]


def _rank_candidates(
    hits: list[dict], phrase: str, alias: str, threshold: float, limit: int,
    requirements: text_requirements.Requirements | None = None,
) -> list[dict]:
    candidates = {}
    sizes = text_query.screen_sizes(phrase)
    color = text_query.dress_color(alias) if requirements is None else None
    alias_words = set(text_query.words(alias))
    for hit in hits:
        payload = hit.get("payload") or {}
        title = _plain(payload.get("title") or payload.get("name"))
        known_sizes = text_query.screen_sizes(title) if sizes else set()
        if not title or (requirements and not requirements.matches(payload)):
            continue
        if not requirements and known_sizes and sizes.isdisjoint(known_sizes):
            continue
        known_color = text_query.dress_color(payload.get("text_catalogue_title") or title) if color else None
        if known_color and known_color != color:
            continue
        key = (payload.get("product_id"), str(payload.get("sku") or title))
        document = _plain(payload.get("text_document"), 1100) or title
        categories = payload.get("text_categories") or []
        verified_category = any(set(text_query.words(category)) == alias_words for category in categories)
        verified_alias = alias != phrase and any(
            alias_words.issubset(text_query.words(name))
            for name in (title, payload.get("text_catalogue_title") or "")
        )
        candidates.setdefault(key, (title, document, hit, bool(requirements) or verified_category or verified_alias))
    entries = list(candidates.values())
    if not entries:
        return []
    titles = list(dict.fromkeys(title for title, _, _, _ in entries))
    model_scores = dict(zip(titles, text_embedding.rank(alias, titles)))
    documents = list(dict.fromkeys(
        document for title, document, _, verified in entries
        if document not in model_scores and (verified or model_scores[title] >= 0.50)
    ))
    if documents:
        model_scores.update(zip(documents, text_embedding.rank(alias, documents)))
    scores = []
    for title, document, hit, verified in entries:
        title_score = model_scores[title]
        if verified:
            # Direct title or category evidence can qualify a product with an opaque title.
            combined = max(title_score, model_scores.get(document, title_score))
            score = max(combined, 0.70 + 0.25 * combined)
        elif title_score >= 0.50:
            score = max(title_score, model_scores.get(document, title_score))
        else:
            # A feature mentioned in a description can belong to a different product type.
            score = title_score
        scores.append((score, hit))
    scores.sort(key=lambda entry: entry[0], reverse=True)
    floor = max(threshold, 0.5)
    return [{**hit, "score": score} for score, hit in scores[:limit] if score >= floor]


def search(
    ai_tenant_id: str, phrase: str, limit: int, threshold: float, *, locale: str | None = None,
) -> tuple[str | None, list[dict]]:
    tenant = tenants.lookup(ai_tenant_id, strict=True)
    if tenant is not None and not tenant.is_active:
        return None, []

    base = qdrant.base_collection_name(ai_tenant_id)
    phrase = text_query.clean(phrase)
    if not text_query.words(phrase):
        return (base if tenant else None), []
    intent = text_query.intent(phrase)
    requirements = text_requirements.parse(intent)
    if not requirements and (requirements := text_requirements.parse(text_query.with_taa(intent))):
        intent = text_query.with_taa(intent)
    alias = text_query.catalogue_alias(intent)

    title_first = not requirements or (requirements.type_only and alias == intent)
    if tenant is not None:
        locale = (locale or "").strip()
        if not locale and any(unicodedata.name(c, "").startswith("ARABIC LETTER") for c in phrase):
            locale = "ar"
        locale = locale or tenant.locale
        if locale and locale.replace("_", "-").split("-", 1)[0].lower() == "ar":
            locale = "ar"
    elif qdrant.collection_info(base, timeout=3.0, strict=True) is None:
        return None, []

    if requirements and requirements.unsupported:
        return base, []

    index = collection_name(ai_tenant_id)
    if title_first:
        for query in dict.fromkeys((phrase, intent)):
            live = _title_matches(tenant, query, limit, threshold, locale, requirements) if tenant else []
            hits = live
            if len(live) < limit:
                hits = _unique_products(
                    live + _indexed_title_matches(index, query, limit, threshold, requirements)
                )[:limit]
            if hits:
                original = tenants.collection_on_page(tenant.page_id) if live and tenant.page_id else None
                return (original or base) if live else index, hits

    indexed = qdrant.collection_info(index, timeout=3.0, strict=True) is not None
    if not indexed and (tenant is None or not tenant.laravel_base_url):
        return base, []

    try:
        vector, = text_embedding.embed([alias], query=True)
        hits = qdrant.search(
            index, vector, max(24, limit), TEXT_MIN_SIMILARITY, timeout=4.0, strict=True,
        ) if indexed else []
        if tenant is not None:
            hits = _catalogue_candidates(tenant, intent, alias, vector, limit, locale, requirements) + hits
        return (index if indexed else base), _rank_candidates(hits, intent, alias, threshold, limit, requirements)
    except RuntimeError:
        raise
    except Exception as error:
        raise RuntimeError(f"Text ranking failed ({type(error).__name__})") from error
