"""Regression checks for selecting and projecting the active image index."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imagesearch import text_follow, text_search


class SourcesTests(unittest.TestCase):
    def test_follows_active_pointer_and_ignores_other_rebuilds(self):
        names = {
            "tenant_products_tn_a", "tenant_products_tn_a_1234567890",
            "tenant_products_tn_a_2234567890", "tenant_products_tn_legacy",
            "tenant_products_tn_disabled", "tenant_products_tn_unpublished_1234567890",
        }
        registrations = {
            "tn_a": (True, "tenant_products_tn_a_1234567890"),
            "tn_wrong": (True, "tenant_products_tn_a_1234567890"),
            "tn_disabled": (False, "tenant_products_tn_disabled"),
        }
        self.assertEqual(text_follow._sources(names, registrations), {
            "tn_a": "tenant_products_tn_a_1234567890", "tn_legacy": "tenant_products_tn_legacy",
        })

    def test_cleanup_targets_only_current_text_collections_without_an_image_source(self):
        alias = text_search.collection_name("tn_a")
        other_alias = text_search.collection_name("tn_b")
        names = {f"{alias}_data", f"{other_alias}_data", "tenant_products_tn_a", "imagesearch_bootstrap_locks"}
        self.assertEqual(text_follow._orphaned(names, {"tn_a": "tenant_products_tn_a"}), {f"{other_alias}_data"})


class DocumentsTests(unittest.TestCase):
    tenant = "tn_a"
    collection = "tenant_products_tn_a"
    alias = text_search.collection_name(tenant)

    def project(self, points, *, ending_count=None, total_without_filter=None):
        counts = iter([len(points), len(points) if ending_count is None else ending_count])
        owner_filter = {"must": [{"key": "ai_tenant_id", "match": {"value": self.tenant}}]}

        def handle(request):
            body = json.loads(request.content)
            if request.url.path.endswith("/count"):
                if "filter" not in body:
                    self.assertIsNotNone(total_without_filter)
                    count = total_without_filter
                else:
                    self.assertEqual(body["filter"], owner_filter)
                    count = next(counts)
                return httpx.Response(200, json={"result": {"count": count}})
            self.assertEqual(body["filter"], owner_filter)
            return httpx.Response(200, json={"result": {"points": points, "next_page_offset": None}})

        with httpx.Client(base_url="https://qdrant.test", transport=httpx.MockTransport(handle)) as client:
            return text_follow._image_documents(client, self.tenant, self.collection, self.alias)

    def test_keeps_one_document_across_images_and_uses_catalogue_fields(self):
        canonical = str(uuid5(NAMESPACE_URL, f"{self.collection}:A"))
        payload = {"ai_tenant_id": self.tenant, "product_id": 1, "sku": "A", "name": "بنطلون",
                   "raw_product": {"categories": [{"name": "ملابس"}]}}
        documents = self.project([
            {"id": canonical, "payload": {**payload, "image_url": "primary"}},
            {"id": str(uuid5(NAMESPACE_URL, "variant")), "payload": {**payload, "image_url": "variant"}},
        ])
        self.assertEqual(len(documents), 1)
        document, row = next(iter(documents.values()))
        self.assertIn("ملابس", document)
        self.assertEqual(row["image_url"], "primary")

    def test_protects_against_an_incomplete_scan_or_foreign_product(self):
        point = {"id": 1, "payload": {"ai_tenant_id": self.tenant, "product_id": 1}}
        with self.assertRaisesRegex(RuntimeError, "changed while scrolling"):
            self.project([point], ending_count=2)
        with self.assertRaisesRegex(RuntimeError, "unverified tenant ownership"):
            self.project([{"id": 1, "payload": {"ai_tenant_id": "tn_elsewhere", "product_id": 1}}])

    def test_foreign_only_index_does_not_overwrite_existing_text(self):
        with self.assertRaisesRegex(RuntimeError, "none are verified"):
            self.project([], total_without_filter=5)


if __name__ == "__main__":
    unittest.main()
