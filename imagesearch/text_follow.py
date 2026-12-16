"""Keep text collections synchronized with the shared image collections."""
from __future__ import annotations

import logging
import re
import time
from uuid import NAMESPACE_URL, uuid5

import httpx
from sqlalchemy import text

from imagesearch import qdrant, tenants, text_search, text_sync
from imagesearch.config import BOOTSTRAP_LOCK_TTL, QDRANT_URL, TEXT_FOLLOW_INTERVAL

logger = logging.getLogger(__name__)
_IMAGE_PREFIX = "tenant_products_"
_REBUILD_SUFFIX = re.compile(r"_[0-9]{9,}$")
_TEXT_PREFIX = text_search.collection_name("").rsplit("_", 1)[0] + "_"
_TEXT_COLLECTION = re.compile(re.escape(_TEXT_PREFIX) + r"[0-9a-f]{32}_data\Z")
_COORDINATOR_LOCK = text_sync.lock_id("imagesearch:text-follow")
_RESULT_FIELDS = (
    "ai_tenant_id", "page_id", "product_id", "sku", "product_sku", "name",
    "title", "price", "currency", "in_stock", "qty", "type", "url", "image_url",
)
_DOCUMENT_FIELDS = ("name", "title", "categories", "category", "description", "short_description", "translations")


def _sources(names: set[str], registrations: dict[str, tuple[bool, str | None]]) -> dict[str, str]:
    sources = {}
    for tenant_id, (active, current) in registrations.items():
        if not active:
            continue
        base = qdrant.base_collection_name(tenant_id)
        if current in names and (current == base or re.fullmatch(re.escape(base) + r"_[0-9]{9,}", current)):
            sources[tenant_id] = current
        elif base in names:
            sources[tenant_id] = base

    # An image bootstrap may use supplied credentials, so its tenant need
    # not have a chatbot row. Only the stable, owned collection is eligible.
    for name in names:
        if not name.startswith(_IMAGE_PREFIX):
            continue
        tenant_id = name[len(_IMAGE_PREFIX):]
        if (re.fullmatch(r"[a-z0-9_]+", tenant_id) and not _REBUILD_SUFFIX.search(tenant_id)
                and tenant_id not in registrations and tenant_id != "unknown"):
            sources[tenant_id] = name
    return sources


def _inventory(connection, client: httpx.Client) -> tuple[set[str], dict[str, str]]:
    rows = connection.execute(text(
        'SELECT t.ai_tenant_id, t.is_active, p.qdrant_collection_name '
        'FROM tenants t LEFT JOIN "PagesTable" p ON CAST(p.page_id AS TEXT) = CAST(t.facebook_page_id AS TEXT) '
        'WHERE t.ai_tenant_id IS NOT NULL AND t.ai_tenant_id <> \'\''
    ))
    registrations = {row[0]: (bool(row[1]), row[2]) for row in rows}
    response = client.get("/collections")
    response.raise_for_status()
    names = {row["name"] for row in response.json()["result"]["collections"]}
    return names, _sources(names, registrations)


def _count(client: httpx.Client, collection: str, *, owner_filter: dict | None = None) -> int:
    request = {"exact": True}
    if owner_filter is not None:
        request["filter"] = owner_filter
    response = client.post(f"/collections/{collection}/points/count", json=request)
    response.raise_for_status()
    return response.json()["result"]["count"]


def _image_documents(
    client: httpx.Client, tenant_id: str, collection: str, alias: str,
) -> dict[str, tuple[str, dict]]:
    owner_filter = {"must": [{"key": "ai_tenant_id", "match": {"value": tenant_id}}]}
    expected = _count(client, collection, owner_filter=owner_filter)
    if expected == 0 and _count(client, collection) != 0:
        raise RuntimeError("Image collection contains points, but none are verified for this tenant")
    candidates = {}
    point_ids = set()
    preferred_ids = {}
    request = {
        "limit": 256,
        "filter": owner_filter,
        "with_vector": False,
        "with_payload": [*_RESULT_FIELDS, "description", "updated_at",
                         *(f"raw_product.{field}" for field in _DOCUMENT_FIELDS)],
    }
    while True:
        response = client.post(f"/collections/{collection}/points/scroll", json=request)
        response.raise_for_status()
        result = response.json()["result"]
        for point in result["points"]:
            point_id = str(point["id"])
            if point_id in point_ids:
                raise RuntimeError("Image collection changed while scrolling")
            point_ids.add(point_id)
            payload = point.get("payload") or {}
            if payload.get("ai_tenant_id") != tenant_id:
                raise RuntimeError("Image collection contains a point with unverified tenant ownership")
            product_id = payload.get("product_id")
            if product_id is None:
                continue
            sku = str(payload.get("sku") or payload.get("product_sku") or product_id)
            if sku not in preferred_ids:
                preferred_ids[sku] = str(uuid5(NAMESPACE_URL, f"{collection}:{sku}"))
            # A product may have a point per photo and colour. Prefer the
            # newest payload, then the canonical photo when versions tie.
            rank = (str(payload.get("updated_at") or ""), point_id == preferred_ids[sku], point_id)
            key = str(product_id)
            if key not in candidates or rank > candidates[key][0]:
                candidates[key] = (rank, payload)
        offset = result.get("next_page_offset")
        if offset is None:
            break
        if offset == request.get("offset"):
            raise RuntimeError("Image collection scroll did not advance")
        request["offset"] = offset

    if len(point_ids) != expected or _count(client, collection, owner_filter=owner_filter) != expected:
        raise RuntimeError("Image collection changed while scrolling")

    documents = {}
    for product_id, (_, payload) in candidates.items():
        raw = payload.get("raw_product")
        product = dict(raw) if isinstance(raw, dict) else {}
        product["description"] = product.get("description") or payload.get("description")
        title = payload.get("name") or payload.get("title") or ""
        document = text_search.product_document(product, title)
        if document:
            fields = {key: payload.get(key) for key in _RESULT_FIELDS}
            fields["text_categories"] = text_search.product_categories(product)
            point_id, item = text_sync.document_point(alias, product_id, document, fields)
            documents[point_id] = item
    return documents


def _image_bootstrap_running(tenant_id: str) -> bool:
    lease = qdrant.read_lock(tenant_id, strict=True) or {}
    return lease.get("state") == "running" and time.time() - float(lease["started_at"]) < BOOTSTRAP_LOCK_TTL


def _orphaned(names: set[str], sources: dict[str, str]) -> set[str]:
    expected = {f"{text_search.collection_name(tenant_id)}_data" for tenant_id in sources}
    return {name for name in names if _TEXT_COLLECTION.fullmatch(name)} - expected


def reconcile(previously_missing: set[str]) -> set[str]:
    engine = tenants._get_engine()
    if engine is None:
        raise RuntimeError("DATABASE_URL is required for text following")
    with engine.begin() as coordinator, httpx.Client(
        base_url=QDRANT_URL, headers=qdrant.headers(), timeout=30,
    ) as client:
        held = coordinator.execute(text("SELECT pg_try_advisory_xact_lock(:key)"),
                                   {"key": _COORDINATOR_LOCK}).scalar()
        if not held:
            return set()
        names, sources = _inventory(coordinator, client)
        for tenant_id, source in sorted(sources.items()):
            try:
                if _image_bootstrap_running(tenant_id):
                    continue

                def assert_current():
                    _, current = _inventory(coordinator, client)
                    if current.get(tenant_id) != source or _image_bootstrap_running(tenant_id):
                        raise RuntimeError("Active image collection changed during text synchronization")

                def load(alias):
                    documents = _image_documents(client, tenant_id, source, alias)
                    assert_current()
                    return documents

                stats = text_sync.reconcile_documents(tenant_id, load, before_publish=assert_current)
                if any(stats.get(field) for field in ("embedded", "metadata_updated", "deleted")):
                    logger.info("Followed image collection %s for %s: %s", source, tenant_id, stats)
            except (httpx.HTTPError, RuntimeError, ValueError) as error:
                reason = str(error) if isinstance(error, RuntimeError) else type(error).__name__
                logger.warning("Text follow deferred for %s (%s)", tenant_id, reason)

        missing = _orphaned(names, sources)
        for collection in sorted(missing & previously_missing):
            # Confirm absence again after acquiring the same lock used by
            # manual and automatic text writes for this collection.
            with engine.begin() as lock:
                held = lock.execute(text("SELECT pg_try_advisory_xact_lock(:key)"),
                                    {"key": text_sync.lock_id(collection.removesuffix("_data"))}).scalar()
                if not held:
                    continue
                fresh_names, fresh_sources = _inventory(coordinator, client)
                if collection in _orphaned(fresh_names, fresh_sources):
                    response = client.delete(f"/collections/{collection}")
                    response.raise_for_status()
                    logger.info("Removed text collection %s after its image collection was removed", collection)
        return missing


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logger.info("Text follower started with a %g-second interval", TEXT_FOLLOW_INTERVAL)
    missing = set()
    while TEXT_FOLLOW_INTERVAL > 0:
        try:
            missing = reconcile(missing)
        except Exception as error:
            missing = set()
            logger.error("Text follow pass failed (%s)", type(error).__name__)
        time.sleep(TEXT_FOLLOW_INTERVAL)


if __name__ == "__main__":
    main()
