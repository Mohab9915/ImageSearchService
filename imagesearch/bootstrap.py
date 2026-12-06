"""Deciding whether a tenant needs indexing, and doing it if so.

The rule this service is built around: **embed a tenant's products if and
only if that tenant has no collection in Qdrant.** A tenant the chatbot has
already indexed is left alone -- its vectors are already there, re-embedding
them would cost hours of CPU to produce the same numbers, and doing it while
the chatbot is reading would serve a half-built catalog to customers.

`resolve` answers "which collection is this tenant's, and is it usable?".
`bootstrap_if_missing` acts on that answer.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Dict, Optional
from urllib.parse import quote

import httpx

from imagesearch import qdrant, tenants
from imagesearch.config import ALLOW_FORCE_REINDEX, BOOTSTRAP_LOCK_TTL

logger = logging.getLogger(__name__)

# Guards the decide-then-act window inside one process. The Qdrant lease in
# qdrant.py guards it across processes; this just avoids two threads of the
# same worker racing to take that lease.
_local = threading.Lock()

# Bootstraps in flight, by tenant, so a status call can report on one.
_running: Dict[str, Dict[str, Any]] = {}


@dataclass
class Resolution:
    """What we know about a tenant's index."""
    ai_tenant_id: str
    collection: Optional[str]      # the name to search, if there is one
    exists: bool                   # Qdrant has it
    points: int                    # how many vectors are in it
    indexed: bool                  # exists AND has points -- safe to search
    source: str                    # how the name was arrived at


def resolve(ai_tenant_id: str, refresh: bool = False) -> Resolution:
    """Find a tenant's collection without creating anything.

    Two sources, and they can disagree. The page row in Postgres is what the
    chatbot itself reads through, so it wins; the Qdrant names are the
    fallback for a tenant whose page row was never written -- and the only
    source at all when this service runs without a database.
    """
    name: Optional[str] = None
    source = "none"

    tenant = tenants.lookup(ai_tenant_id)
    if tenant and tenant.page_id:
        recorded = tenants.collection_on_page(tenant.page_id)
        if recorded:
            name, source = recorded, "page_row"

    if not name:
        derived = qdrant.collection_for_tenant(ai_tenant_id, refresh=refresh)
        if derived:
            name, source = derived, "qdrant_name"

    if not name:
        return Resolution(ai_tenant_id, None, False, 0, False, "none")

    info = qdrant.collection_info(name)
    if info is None:
        # The page names a collection that is no longer there. Fall back to
        # whatever Qdrant actually holds before concluding the tenant is
        # unindexed -- a rebuild may have moved it.
        derived = qdrant.collection_for_tenant(ai_tenant_id, refresh=True)
        if derived and derived != name:
            info = qdrant.collection_info(derived)
            if info is not None:
                name, source = derived, "qdrant_name_after_stale_page_row"

    if info is None:
        return Resolution(ai_tenant_id, name, False, 0, False, source + "_missing")

    points = int(info.get("points_count") or 0)
    return Resolution(ai_tenant_id, name, True, points, points > 0, source)


@lru_cache(maxsize=256)
def _catalogue_total(ai_tenant_id: str, minute: int) -> Optional[int]:
    # Older chatbot workers don't persist the total. Limit how often polling
    # can ask Laravel for it, including when Laravel is unavailable.
    try:
        client, _, _ = _client_for(ai_tenant_id, None, None)
        return client.product_total()
    except Exception:
        logger.debug("[BOOTSTRAP] Could not read catalogue total for %s", ai_tenant_id)
        return None


def _unix_time(value: datetime) -> float:
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()


def status(ai_tenant_id: str) -> Dict[str, Any]:
    """Everything a caller might want to know before searching."""
    res = resolve(ai_tenant_id)
    out = asdict(res)

    live_collection = res.collection if res.indexed else None
    latest, published = tenants.catalogue_pulls(ai_tenant_id, live_collection)
    lock = qdrant.read_lock(ai_tenant_id) or {}
    running = None
    if (latest and latest["status"] in ("queued", "running")
            and time.time() - _unix_time(latest["updated_at"] or latest["created_at"])
            < BOOTSTRAP_LOCK_TTL):
        total = latest["total_expected"]
        if total is None:
            total = _catalogue_total(ai_tenant_id, int(time.time() // 60))
        running = {
            "job_id": latest["job_id"],
            "phase": "starting" if latest["status"] == "queued" else "indexing",
            "collection": latest["collection_name"],
            "processed": latest["processed"] or 0,
            "indexed": latest["indexed"] or 0,
            "total": total,
        }
    if running is None:
        running = _running.get(ai_tenant_id)
    if running is None and lock.get("state") == "running":
        if time.time() - (lock.get("started_at") or 0) < BOOTSTRAP_LOCK_TTL:
            running = {"phase": "indexing", "processed": 0, "total": None}
    if running:
        running = dict(running)
        total = running.get("total")
        processed = running.get("processed", running.get("pulled", 0))
        running["percent"] = round(100 * processed / total, 1) if total else None
    out["running"] = running

    out["last_bootstrap"] = lock if lock.get("state") == "completed" and res.indexed else None
    if published:
        out["last_bootstrap"] = {
            "state": "completed",
            "job_id": published["job_id"],
            "collection": live_collection,
            "finished_at": _unix_time(published["finished_at"]),
            "processed": published["processed"] or 0,
            "total": (published["total_expected"] if published["total_expected"] is not None
                      else published["processed"]),
        }
    if latest and latest["status"] == "failed":
        out["last_bootstrap_failure"] = {
            "job_id": latest["job_id"],
            "collection": latest["collection_name"],
            "finished_at": _unix_time(latest["finished_at"]) if latest["finished_at"] else None,
        }
    return out


def _client_for(ai_tenant_id: str,
                laravel_base_url: Optional[str],
                laravel_token: Optional[str]):
    """A catalog client from the request, or from the tenants table."""
    from imagesearch.catalog import CatalogClient

    if laravel_base_url and laravel_token:
        return CatalogClient(laravel_base_url, laravel_token, ai_tenant_id), None, None

    tenant = tenants.lookup(ai_tenant_id)
    if not tenant:
        raise ValueError(
            f"Unknown tenant {ai_tenant_id}. Either set DATABASE_URL so this "
            f"service can read the tenants table, or send laravel_base_url "
            f"and laravel_token with the request."
        )
    if not tenant.laravel_base_url or not tenant.laravel_token:
        raise ValueError(f"Tenant {ai_tenant_id} has no Laravel credentials on file")

    return (CatalogClient(tenant.laravel_base_url, tenant.laravel_token, ai_tenant_id),
            tenant.currency, tenant.locale)


def request_rebuild(ai_tenant_id: str, *, limit: int, wait: bool) -> Dict[str, Any]:
    """Ask the chatbot to build a replacement without touching the live index."""
    result = {"ai_tenant_id": ai_tenant_id}
    if limit or wait:
        return {**result, "status": "refused",
                "detail": "A forced reload runs in the background and must include the whole catalogue."}

    base_url = os.environ.get("CHATBOT_REBUILD_URL", "").rstrip("/")
    token = os.environ.get("CATALOG_REBUILD_TOKEN", "")
    if not base_url or not token:
        return {**result, "status": "refused", "detail": "The catalogue rebuild service is not configured."}

    try:
        response = httpx.post(
            f"{base_url}/tenants/{quote(ai_tenant_id, safe='')}/catalog/rebuild",
            headers={"Authorization": f"Bearer {token}"},
            timeout=8.0,
        )
        if response.status_code == 409:
            return {**result, "status": "refused", "detail": response.json()["detail"]}
        if response.status_code != 202:
            logger.warning("[BOOTSTRAP] Rebuild gateway returned %s for %s",
                           response.status_code, ai_tenant_id)
            return {**result, "status": "failed",
                    "detail": "The catalogue rebuild service did not confirm a job."}
        job_id = response.json()["job_id"]
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("Missing catalogue rebuild job ID")
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        logger.warning("[BOOTSTRAP] Rebuild gateway could not confirm %s: %s",
                       ai_tenant_id, type(exc).__name__)
        return {**result, "status": "failed",
                "detail": "Could not confirm a rebuild job. Check tenant status before retrying."}

    return {**result, "status": "accepted", "job_id": job_id,
            "detail": "Catalogue rebuild queued or already running. Poll GET /tenants/{id} for progress."}


def bootstrap_if_missing(
    ai_tenant_id: str,
    *,
    laravel_base_url: Optional[str] = None,
    laravel_token: Optional[str] = None,
    limit: int = 0,
    force: bool = False,
) -> Dict[str, Any]:
    """Index a tenant's catalog, but only if it has never been indexed.

    Returns a dict whose `status` is one of:
      skipped   -- already indexed; nothing was embedded
      locked    -- another process is bootstrapping this tenant right now
      completed -- the catalog was pulled and embedded
      failed    -- something went wrong; `detail` says what

    `force` re-embeds a tenant that already has a collection. It is refused
    unless ALLOW_FORCE_REINDEX is set on the service, because the ordinary
    way to rebuild a catalog is the chatbot's own sync, which builds into a
    fresh collection and swaps only on success. This one writes in place.
    """
    if force and not ALLOW_FORCE_REINDEX:
        return {
            "status": "failed",
            "ai_tenant_id": ai_tenant_id,
            "detail": "Offline in-place indexing requires ALLOW_FORCE_REINDEX=true.",
        }

    with _local:
        res = resolve(ai_tenant_id, refresh=True)

        if res.indexed and not force:
            logger.info("[BOOTSTRAP] %s already indexed (%s, %d points) -- skipping",
                        ai_tenant_id, res.collection, res.points)
            return {
                "status": "skipped",
                "ai_tenant_id": ai_tenant_id,
                "collection": res.collection,
                "points": res.points,
                "detail": "tenant already has a collection; nothing was embedded",
            }

        if not qdrant.take_lock(ai_tenant_id, BOOTSTRAP_LOCK_TTL):
            return {
                "status": "locked",
                "ai_tenant_id": ai_tenant_id,
                "detail": "another bootstrap for this tenant is already running",
            }

        _running[ai_tenant_id] = {"phase": "starting", "indexed": 0}

    # An existing-but-empty collection is reused rather than renamed: the
    # chatbot's page row may already point at it.
    collection = res.collection or qdrant.base_collection_name(ai_tenant_id)

    try:
        client, currency, locale = _client_for(ai_tenant_id, laravel_base_url, laravel_token)

        # Fail before creating anything if the credentials are wrong. A
        # collection created for a tenant we cannot pull would make every
        # later call believe the tenant is indexed.
        if not client.reachable():
            raise RuntimeError(
                f"Laravel catalog at {client.base_url} did not answer -- "
                f"check the base url and token"
            )

        from imagesearch.catalog import pull_products
        from imagesearch.indexer import index_products

        progress = {"phase": "indexing", "collection": collection,
                    "pulled": 0, "processed": 0, "total": None}
        _running[ai_tenant_id] = progress
        logger.info("[BOOTSTRAP] %s -> %s : pulling and embedding",
                    ai_tenant_id, collection)

        tenant = tenants.lookup(ai_tenant_id)
        stats = index_products(
            collection_name=collection,
            products=pull_products(client, progress=progress),
            ai_tenant_id=ai_tenant_id,
            page_id=tenant.page_id if tenant else None,
            limit=limit,
            force_reindex=force,
            default_currency=currency,
            locale=locale,
            progress=progress,
        )

        qdrant.list_collections(refresh=True)
        qdrant.release_lock(ai_tenant_id, "completed")
        logger.info("[BOOTSTRAP] %s finished: %s", ai_tenant_id, stats)

        return {
            "status": "completed",
            "ai_tenant_id": ai_tenant_id,
            "collection": collection,
            "points": qdrant.point_count(collection),
            **stats,
        }

    except Exception as e:
        logger.error("[BOOTSTRAP] %s failed: %s", ai_tenant_id, e)
        qdrant.release_lock(ai_tenant_id, "failed", str(e)[:500])
        return {
            "status": "failed",
            "ai_tenant_id": ai_tenant_id,
            "collection": collection,
            "detail": str(e)[:500],
        }
    finally:
        _running.pop(ai_tenant_id, None)
