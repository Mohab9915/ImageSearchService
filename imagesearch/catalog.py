"""Pulling a tenant's catalog out of their Laravel backend.

Only used by a bootstrap. Once a tenant has a collection, the chatbot's own
catalog sync keeps it current and this code never runs for them again.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Iterator, List, Optional

import httpx

logger = logging.getLogger(__name__)

# A catalog page is far heavier than any other call to these backends: one
# page of products with many variants and images was measured at 31s on a
# live tenant, with its neighbours at 2-4s. At an ordinary timeout that page
# fails every retry, and a page that cannot be fetched aborts the whole pull.
CATALOG_TIMEOUT = float(os.environ.get("LARAVEL_CATALOG_TIMEOUT", "60"))

# Ask for fewer products per request each time a page fails. A backend that
# cannot assemble 100 products in one response -- a hard cap on `limit`, a
# memory ceiling, a gateway timeout -- fails an identical retry identically,
# so retrying unchanged only burns the budget.
PAGE_SIZE_LADDER = [100, 50, 25, 10]
MAX_RETRIES = int(os.environ.get("PULL_MAX_RETRIES", "4"))
MAX_PAGES = int(os.environ.get("PULL_MAX_PAGES", "2000"))


class CatalogClient:
    """Read products and categories from a tenant's Laravel catalogue."""

    def __init__(self, base_url: str, api_token: str, ai_tenant_id: str = ""):
        self.base_url = (base_url or "").rstrip("/")
        self.api_token = api_token
        self.ai_tenant_id = ai_tenant_id

    def _headers(self) -> dict:
        headers = {"Accept": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        return headers

    def list_products_page(self, *, limit: int, page: int) -> dict:
        resp = httpx.get(
            f"{self.base_url}/products",
            params={"limit": limit, "page": page},
            headers=self._headers(),
            timeout=CATALOG_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()

    def search_products(
        self, phrase: str, *, limit: int, locale: str | None = None, category_id: int | None = None,
    ) -> list[dict]:
        params = {"limit": limit}
        if phrase:
            params["name"] = phrase
        if category_id is not None:
            params["category_id"] = category_id
        if locale:
            params["locale"] = locale
        return list(self._search_pages("products", params, limit))

    def search_categories(self) -> list[dict]:
        return list(self._search_pages("categories", {}, None))

    def _search_pages(self, endpoint: str, params: dict, limit: int | None) -> Iterator[dict]:
        remaining = limit
        deadline = time.monotonic() + 4.0
        for page in range(1, MAX_PAGES + 1):
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                raise httpx.ReadTimeout(f"{endpoint} search exceeded its time budget")
            response = httpx.get(
                f"{self.base_url}/{endpoint}",
                params={**params, "page": page} if page > 1 else params,
                headers=self._headers(), timeout=min(3.0, timeout),
            )
            response.raise_for_status()
            data = response.json()
            items = _items(data)
            yield from items[:remaining]
            if remaining is not None:
                remaining -= len(items)
                if remaining <= 0:
                    return
            meta = data.get("meta") if isinstance(data, dict) else None
            last_page = _page_number(meta.get("last_page")) if isinstance(meta, dict) else None
            if not items or last_page is None or page >= last_page:
                return
            if _page_number(meta.get("current_page")) != page:
                raise ValueError(f"Unexpected page number for {endpoint}")

    def product_total(self) -> Optional[int]:
        response = httpx.get(
            f"{self.base_url}/products",
            params={"limit": 1, "page": 1},
            headers=self._headers(),
            timeout=4.0,
        )
        response.raise_for_status()
        total = _page_number((response.json().get("meta") or {}).get("total"))
        return total if total is not None and total >= 0 else None

    def reachable(self) -> bool:
        """One cheap call, so a bootstrap fails fast on bad credentials
        rather than after taking the lock and creating a collection."""
        try:
            self.list_products_page(limit=1, page=1)
            return True
        except Exception as e:
            logger.warning("[CATALOG] %s unreachable: %s", self.base_url, e)
            return False


def _items(data: Any) -> List[Dict[str, Any]]:
    items = data.get("data", data) if isinstance(data, dict) else data
    return items if isinstance(items, list) else []


def _page_number(value: Any) -> Optional[int]:
    # Laravel can return cached counts as strings on some pages.
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        try:
            return int(value)
        except ValueError:
            return None
    return None


def pull_products(
    client: CatalogClient,
    progress: Optional[Dict[str, Any]] = None,
    *,
    require_complete: bool = False,
) -> Iterator[Dict[str, Any]]:
    """Stream every product, page by page.

    Sequential rather than concurrent: a bootstrap is a one-off, and the
    embedding that follows costs orders of magnitude more than the fetch, so
    there is nothing to win here and a slower pull is gentler on a merchant's
    backend.
    """
    ladder = list(PAGE_SIZE_LADDER)
    size_idx = 0
    page = 1
    total = 0
    expected_total = None

    while page <= MAX_PAGES:
        data = None
        attempt = 0

        while attempt < MAX_RETRIES:
            try:
                data = client.list_products_page(limit=ladder[size_idx], page=page)
                break
            except Exception as e:
                # Only resize while still on the first page: `page` indexes
                # into fixed-size pages, so changing the size later would
                # silently skip or repeat products.
                if page == 1 and size_idx + 1 < len(ladder):
                    size_idx += 1
                    logger.warning("[CATALOG] page 1 failed (%s) -- retrying at %d per page",
                                   e, ladder[size_idx])
                    continue

                attempt += 1
                if attempt >= MAX_RETRIES:
                    raise RuntimeError(
                        f"Gave up pulling page {page} after {MAX_RETRIES} attempts: {e}"
                    ) from e
                wait_for = min(2 ** attempt, 30)
                logger.warning("[CATALOG] page %d failed (attempt %d/%d): %s -- retrying in %ss",
                               page, attempt, MAX_RETRIES, e, wait_for)
                time.sleep(wait_for)

        if progress is not None and progress.get("total") is None and isinstance(data, dict):
            catalog_total = (data.get("meta") or {}).get("total")
            if isinstance(catalog_total, int):
                progress["total"] = catalog_total

        items = _items(data)
        if require_complete:
            # A reconciliation can delete stale points. Require a complete
            # catalogue snapshot before treating a missing product as deleted.
            meta = data.get("meta") if isinstance(data, dict) else None
            if not isinstance(meta, dict) or not isinstance(data.get("data"), list):
                raise RuntimeError("Catalogue response is missing pagination metadata")
            page_total, per_page, last_page, current_page = (
                _page_number(meta.get(key)) for key in ("total", "per_page", "last_page", "current_page")
            )
            if (not isinstance(page_total, int) or page_total < 0
                    or not isinstance(per_page, int) or per_page < 1
                    or not isinstance(last_page, int)
                    or last_page != max(1, (page_total + per_page - 1) // per_page)
                    or not page <= last_page <= MAX_PAGES
                    or current_page != page
                    or total != (page - 1) * per_page
                    or len(items) != min(per_page, page_total - total)
                    or (expected_total is not None and page_total != expected_total)):
                raise RuntimeError(f"Catalogue pagination changed or is incomplete at page {page}")
            expected_total = page_total
        if not items:
            break

        for product in items:
            total += 1
            if progress is not None:
                progress["pulled"] = total
            yield product

        logger.info("[CATALOG] pulled page %d (%d products so far)", page, total)
        if require_complete:
            if total == expected_total:
                break
        elif len(items) < ladder[size_idx]:
            break
        page += 1

    logger.info("[CATALOG] pull finished: %d products", total)
