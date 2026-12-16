"""Backfill or reconcile tenant text indexes from their Laravel catalogues."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Callable, Iterator
from typing import TypeVar
from uuid import NAMESPACE_URL, uuid5

import httpx
from sqlalchemy import text

from imagesearch import qdrant, tenants, text_embedding, text_search
from imagesearch.catalog import CatalogClient, pull_products
from imagesearch.config import QDRANT_URL, TEXT_VECTOR_SIZE

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _batches(values: list[T], size: int) -> Iterator[list[T]]:
    for start in range(0, len(values), size):
        yield values[start:start + size]


def document_point(alias: str, product_id: str, document: str, payload: dict) -> tuple[str, tuple[str, dict]]:
    payload = {**payload, "text_document": document, "document_hash": hashlib.sha256(document.encode()).hexdigest()}
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    payload["payload_hash"] = hashlib.sha256(serialized.encode()).hexdigest()
    point_id = str(uuid5(NAMESPACE_URL, f"{alias}:{product_id}"))
    return point_id, (document, payload)


def _catalogue(tenant: tenants.Tenant, alias: str) -> dict[str, tuple[str, dict]]:
    client = CatalogClient(tenant.laravel_base_url, tenant.laravel_token, tenant.ai_tenant_id)
    documents = {}
    seen = set()
    for product in pull_products(client, require_complete=True):
        product_id = product.get("id") if isinstance(product, dict) else None
        if product_id is None or str(product_id) in seen:
            raise RuntimeError("Catalogue contains a missing or duplicate product ID")
        seen.add(str(product_id))

        payload = text_search.product_payload(product, tenant)
        payload["text_categories"] = text_search.product_categories(product)
        document = text_search.product_document(product, payload["title"])
        if not document:
            continue
        point_id, item = document_point(alias, str(product_id), document, payload)
        documents[point_id] = item
    return documents


def _existing(client: httpx.Client, collection: str) -> dict[str, dict]:
    existing = {}
    scroll = {"limit": 256, "with_payload": ["document_hash", "payload_hash"], "with_vector": False}
    while True:
        response = client.post(f"/collections/{collection}/points/scroll", json=scroll)
        response.raise_for_status()
        page = response.json()["result"]
        existing.update((str(point["id"]), point["payload"]) for point in page["points"])
        offset = page["next_page_offset"]
        if offset is None:
            return existing
        if offset == scroll.get("offset"):
            raise RuntimeError("Qdrant scroll did not advance")
        scroll["offset"] = offset


def lock_id(alias: str) -> int:
    return int.from_bytes(hashlib.sha256(alias.encode()).digest()[:8], "big", signed=True)


def sync(tenant: tenants.Tenant) -> dict:
    if not tenant.is_active or not tenant.laravel_base_url:
        raise ValueError("An active tenant with a catalogue URL is required")
    return reconcile_documents(tenant.ai_tenant_id, lambda alias: _catalogue(tenant, alias))


def reconcile_documents(
    ai_tenant_id: str, load_documents: Callable[[str], dict[str, tuple[str, dict]]],
    *, before_publish: Callable[[], None] | None = None,
) -> dict:
    engine = tenants._get_engine()
    if engine is None:
        raise ValueError("DATABASE_URL is required")

    alias = text_search.collection_name(ai_tenant_id)
    collection = f"{alias}_data"
    with engine.begin() as lock:
        held = lock.execute(text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": lock_id(alias)}).scalar()
        if not held:
            return {"status": "locked"}

        # Read and validate the whole catalogue before changing the index. A
        # partial crawl must never turn temporarily missing products into deletes.
        documents = load_documents(alias)
        lock.execute(text("SELECT 1"))
        qdrant.ensure_collection(collection, size=TEXT_VECTOR_SIZE)

        with httpx.Client(base_url=QDRANT_URL, headers=qdrant.headers(), timeout=60) as client:
            existing = _existing(client, collection)
            points_path = f"/collections/{collection}/points"
            to_embed = []
            metadata_updates = []
            for point_id, (document, payload) in documents.items():
                previous = existing.get(point_id) or {}
                if previous.get("document_hash") != payload["document_hash"]:
                    to_embed.append((point_id, document, payload))
                elif previous.get("payload_hash") != payload["payload_hash"]:
                    metadata_updates.append({"overwrite_payload": {"points": [point_id], "payload": payload}})

            if to_embed:
                logger.info("Text sync %s fetched %d products, %d require embeddings",
                            ai_tenant_id, len(documents), len(to_embed))
            for batch in _batches(to_embed, 16):
                vectors = text_embedding.embed([document for _, document, _ in batch])
                points = [
                    {"id": point_id, "vector": vector, "payload": payload}
                    for (point_id, _, payload), vector in zip(batch, vectors, strict=True)
                ]
                lock.execute(text("SELECT 1"))
                response = client.put(points_path, params={"wait": "true"}, json={"points": points})
                response.raise_for_status()

            for batch in _batches(metadata_updates, 64):
                lock.execute(text("SELECT 1"))
                response = client.post(f"{points_path}/batch", params={"wait": "true"}, json={"operations": batch})
                response.raise_for_status()

            stale = sorted(existing.keys() - documents.keys())
            if before_publish is not None:
                before_publish()
            for batch in _batches(stale, 256):
                lock.execute(text("SELECT 1"))
                response = client.post(f"{points_path}/delete", params={"wait": "true"}, json={"points": batch})
                response.raise_for_status()

            # A failed backfill can resume from the private collection. Queries
            # only see the alias after the first complete, acknowledged run.
            response = client.get(f"/collections/{collection}/aliases")
            response.raise_for_status()
            if not any(row["alias_name"] == alias for row in response.json()["result"]["aliases"]):
                lock.execute(text("SELECT 1"))
                response = client.post("/collections/aliases", json={"actions": [
                    {"create_alias": {"collection_name": collection, "alias_name": alias}},
                ]})
                response.raise_for_status()

    return {
        "status": "completed",
        "products": len(documents),
        "embedded": len(to_embed),
        "metadata_updated": len(metadata_updates),
        "deleted": len(stale),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--tenant", action="append", help="Tenant to sync. Repeat for multiple tenants.")
    scope.add_argument("--all", action="store_true", help="Sync all active tenants with a catalogue URL.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    engine = tenants._get_engine()
    if engine is None:
        parser.error("DATABASE_URL is required")
    tenant_ids = args.tenant
    if args.all:
        with engine.connect() as conn:
            tenant_ids = conn.execute(text(
                "SELECT ai_tenant_id FROM tenants WHERE is_active IS TRUE "
                "AND laravel_api_base_url <> '' ORDER BY ai_tenant_id"
            )).scalars().all()

    failed = False
    for tenant_id in dict.fromkeys(tenant_ids):
        try:
            tenant = tenants.lookup(tenant_id)
            if tenant is None:
                raise ValueError("Tenant is unavailable")
            logger.info("Text sync %s %s", tenant_id, sync(tenant))
        except Exception as error:
            failed = True
            logger.error("Text sync %s failed (%s)%s", tenant_id, type(error).__name__,
                         f": {error}" if isinstance(error, (ValueError, RuntimeError)) else "")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
