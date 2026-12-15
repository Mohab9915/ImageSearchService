"""Checks the public text search contract and strict catalogue pagination."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main
from imagesearch import qdrant, tenants, text_search
from imagesearch.catalog import CatalogClient, pull_products


class SearchTests(unittest.TestCase):
    tenant = tenants.Tenant("tn_test", "https://catalog.example/api/v1", "example")

    def request(self, query: str, **options):
        with patch.object(main, "API_TOKEN", "test-token"):
            return TestClient(main.app).post(
                "/search/text",
                headers={"Authorization": "Bearer test-token"},
                json={"ai_tenant_id": self.tenant.ai_tenant_id, "query": query, **options},
            )

    def test_title_matches_use_existing_response_without_embedding(self):
        products = [{"id": 1, "sku": "shirt", "name": "قميص"},
                    {"id": 2, "sku": "pants", "name": "بنطال أسود"}]
        with (patch.object(tenants, "lookup", return_value=self.tenant),
              patch.object(CatalogClient, "search_products", return_value=products),
              patch.object(text_search.text_embedding, "embed") as embed):
            response = self.request("بِنْطال")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["count"], 1)
        self.assertEqual(response.json()["results"][0]["sku"], "pants")
        self.assertGreaterEqual(response.json()["results"][0]["score"], 0.30)
        embed.assert_not_called()

    def test_arabic_catalogue_titles_are_used_without_embedding(self):
        cases = [
            ("شاشة", {}, ["شاشة 32″LED", "حمالة شاشة"]),
            ("تلفزيون", {"locale": "ar-PS"}, ["تلفزيون 50″ SMART"]),
        ]
        for phrase, options, titles in cases:
            with self.subTest(phrase=phrase):
                def catalogue(url, *, params, **kwargs):
                    self.assertEqual(params, {"name": phrase, "limit": 12, "locale": "ar"})
                    products = [
                        {"id": index, "sku": str(index), "name": title}
                        for index, title in enumerate(reversed(titles), start=1)
                    ]
                    return httpx.Response(200, json={"data": products}, request=httpx.Request("GET", url))

                with (patch.object(tenants, "lookup", return_value=self.tenant),
                      patch("imagesearch.catalog.httpx.get", side_effect=catalogue),
                      patch.object(text_search.text_embedding, "embed") as embed):
                    response = self.request(phrase, **options)
                self.assertEqual(response.status_code, 200)
                self.assertEqual([row["title"] for row in response.json()["results"]], titles)
                embed.assert_not_called()

    def test_ignored_title_filter_uses_only_this_tenants_text_collection(self):
        products = [{"id": 1, "sku": "shirt", "name": "قميص"}]
        alias = text_search.collection_name(self.tenant.ai_tenant_id)
        with (patch.object(tenants, "lookup", return_value=self.tenant),
              patch.object(CatalogClient, "search_products", return_value=products),
              patch.object(qdrant, "collection_info", return_value={"points_count": 1}),
              patch.object(text_search.text_embedding, "embed", return_value=[[0.1]]) as embed,
              patch.object(qdrant, "search", return_value=[]) as search):
            response = self.request("ترجمة غير متطابقة", score_threshold=0.92)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"], [])
        embed.assert_called_once_with(["ترجمة غير متطابقة"], query=True)
        search.assert_called_once_with(alias, [0.1], 6, 0.92, timeout=4.0, strict=True)
        self.assertNotEqual(text_search.collection_name("a_b"), text_search.collection_name("a-b"))

    def test_catalogue_timeout_before_backfill_skips_model(self):
        with (patch.object(tenants, "lookup", return_value=self.tenant),
              patch.object(CatalogClient, "search_products", side_effect=httpx.ReadTimeout("test")),
              patch.object(qdrant, "collection_info", return_value=None),
              patch.object(text_search.text_embedding, "embed") as embed):
            response = self.request("بنطال")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"], [])
        embed.assert_not_called()

    def test_embedding_failure_is_retryable(self):
        with (patch.object(tenants, "lookup", return_value=self.tenant),
              patch.object(CatalogClient, "search_products", return_value=[]),
              patch.object(qdrant, "collection_info", return_value={"points_count": 1}),
              patch.object(text_search.text_embedding, "embed", side_effect=RuntimeError("offline"))):
            response = self.request("بنطال")
        self.assertEqual(response.status_code, 503)


class PaginationTests(unittest.TestCase):
    @staticmethod
    def page(number, ids):
        return {"data": [{"id": value} for value in ids],
                "meta": {"current_page": number, "per_page": 2, "total": 3, "last_page": 2}}

    def test_sync_follows_laravel_effective_page_size(self):
        with patch.object(CatalogClient, "list_products_page",
                          side_effect=[self.page(1, [1, 2]), self.page(2, [3])]):
            products = list(pull_products(CatalogClient("", ""), require_complete=True))
        self.assertEqual([row["id"] for row in products], [1, 2, 3])

    def test_incomplete_catalogue_fails_instead_of_looking_like_deletions(self):
        with patch.object(CatalogClient, "list_products_page",
                          side_effect=[self.page(1, [1, 2]), self.page(2, [])]):
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                list(pull_products(CatalogClient("", ""), require_complete=True))

    def test_cached_numeric_pagination_strings_are_valid(self):
        cached = self.page(2, [3])
        cached["meta"] = {key: str(value) for key, value in cached["meta"].items()}
        with patch.object(CatalogClient, "list_products_page",
                          side_effect=[self.page(1, [1, 2]), cached]):
            products = list(pull_products(CatalogClient("", ""), require_complete=True))
        self.assertEqual([row["id"] for row in products], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
