"""Checks the public text search contract and strict catalogue pagination."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import call, patch

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main
from imagesearch import qdrant, tenants, text_lexicon, text_requirements, text_search
from imagesearch.catalog import CatalogClient, pull_products


class SearchTests(unittest.TestCase):
    tenant = tenants.Tenant("tn_test", "https://catalog.example/api/v1", "example")

    def setUp(self):
        text_search._category_vectors.cache_clear()
        self.addCleanup(text_search._category_vectors.cache_clear)
        text_lexicon._cache.clear()
        self.indexed = []
        for name, stub in (
            ("scroll_payloads", lambda index, fields: list(enumerate(self.indexed))),
            ("payloads", lambda index, ids: {point_id: self.indexed[point_id] for point_id in ids}),
        ):
            patcher = patch.object(qdrant, name, side_effect=stub)
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)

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
            ("شاشة", {}, ["شاشة 32″LED", "شاشةLE-55FS 55″LED"], [
                "حمالة شاشة", "ماكنة صناعة القهوة مع شاشة الكترونية", "رسيفر دجتال مع شاشة",
            ]),
            ("تلفزيون", {"locale": "ar-PS"}, ["تلفزيون 50″ SMART"], ["حمالة تلفزيون"]),
        ]
        for phrase, options, titles, accessories in cases:
            with self.subTest(phrase=phrase):
                def catalogue(url, *, params, **kwargs):
                    self.assertIn(params["locale"], ("ar", "en"))
                    self.assertIn(params["name"], (phrase, phrase.replace("ة", "ه")))
                    self.assertEqual(params["limit"], 12)
                    products = [
                        {"id": index, "sku": str(index), "name": title}
                        for index, title in enumerate([*accessories, *titles], start=1)
                    ]
                    return httpx.Response(200, json={"data": products}, request=httpx.Request("GET", url))

                with (patch.object(tenants, "lookup", return_value=self.tenant),
                      patch("imagesearch.catalog.httpx.get", side_effect=catalogue),
                      patch.object(text_search.text_embedding, "embed") as embed):
                    response = self.request(phrase, **options)
                self.assertEqual(response.status_code, 200)
                self.assertEqual([row["title"] for row in response.json()["results"]], titles)
                embed.assert_not_called()

    def test_basic_english_clothing_finds_arabic_products_and_checks_type(self):
        products = {
            "فستان": [
                {"id": 1, "sku": "dress", "name": "فستان تركي"},
                {"id": 2, "sku": "belt", "name": "حزام للفستان"},
            ],
            "بنطلون جينز": [
                {"id": 3, "sku": "jeans", "name": "بنطلون جينز"},
                {"id": 4, "sku": "skirt", "name": "تنورة جينز"},
            ],
        }

        def catalogue(phrase, *, limit, locale=None, category_id=None):
            return products.get(phrase, []) if locale == "ar" else []

        for query in ("dress", "jeans"):
            with (self.subTest(query=query),
                  patch.object(tenants, "lookup", return_value=self.tenant),
                  patch.object(CatalogClient, "search_products", side_effect=catalogue),
                  patch.object(CatalogClient, "search_categories", return_value=[]),
                  patch.object(qdrant, "collection_info", return_value=None),
                  patch.object(text_search.text_embedding, "embed", side_effect=[[[0.1]], []]),
                  patch.object(text_search.text_embedding, "rank", return_value=[0.9])):
                response = self.request(query, locale="en")
            self.assertEqual(response.status_code, 200)
            self.assertEqual([item["sku"] for item in response.json()["results"]], [query])
            text_search._category_vectors.cache_clear()

    def test_spoken_prefix_is_removed_only_after_original_title_lookup(self):
        tv = {"id": 1, "sku": "tv", "name": "تلفزيون SMART"}
        bodysuit = {"id": 2, "sku": "bodysuit", "name": "بدي لايكرا"}
        catalogue = {"تلفزيون": [tv], "بدي لايكرا": [bodysuit]}
        with (patch.object(tenants, "lookup", return_value=self.tenant),
              patch.object(CatalogClient, "search_products",
                           side_effect=lambda phrase, **options: catalogue.get(phrase, [])) as products,
              patch.object(text_search.text_embedding, "embed") as embed):
            spoken = self.request("بدي تلفزيون")
            typed = self.request("بدي لايكرا")
        self.assertEqual([row["sku"] for row in spoken.json()["results"]], ["tv"])
        self.assertEqual([row["sku"] for row in typed.json()["results"]], ["bodysuit"])
        self.assertEqual([call.args[0] for call in products.call_args_list],
                         ["بدي تلفزيون"] * 2 + ["تلفزيون"] * 2 + ["بدي لايكرا"] * 2)
        embed.assert_not_called()

    def test_indexed_titles_are_used_when_catalogue_times_out(self):
        self.indexed = [
            {"product_id": 1, "sku": "set", "title": "طقم مع بلوزة"},
            {"product_id": 2, "sku": "blouse", "title": "بلوزة مشجرة"},
            {"product_id": 3, "sku": "shirt", "title": "قميص"},
        ]
        for query in ("بلوزة", "بلوزه", "بدي بلوزة", "بدي بلوزه"):
            with (self.subTest(query=query),
                  patch.object(tenants, "lookup", return_value=self.tenant),
                  patch.object(CatalogClient, "search_products", side_effect=httpx.ReadTimeout("test")),
                  patch.object(qdrant, "collection_info", return_value={"points_count": 3}),
                  patch.object(text_search.text_embedding, "embed") as embed):
                response = self.request(query)
            self.assertEqual(response.status_code, 200)
            self.assertEqual([row["sku"] for row in response.json()["results"]], ["blouse", "set"])
            embed.assert_not_called()

    def test_arabic_english_and_indexed_titles_are_combined(self):
        hijab = {"id": 1, "sku": "hijab", "name": "حجاب"}
        abaya = {"id": 2, "sku": "abaya", "name": "عباية مع حجاب"}
        indexed = {"product_id": 3, "sku": "set", "title": "طقم مع حجاب"}
        self.indexed = [{"product_id": 1, "sku": "hijab", "title": "حجاب"}, indexed]
        catalogue = {"ar": [hijab], "en": [hijab, abaya]}
        cases = ((6, ["hijab", "abaya", "set"]), (2, ["hijab", "abaya"]))
        for limit, expected in cases:
            with (self.subTest(limit=limit),
                  patch.object(tenants, "lookup", return_value=self.tenant),
                  patch.object(CatalogClient, "search_products",
                               side_effect=lambda phrase, *, limit, locale: catalogue[locale])):
                response = self.request("حجاب", limit=limit)
            self.assertEqual([row["sku"] for row in response.json()["results"]], expected)

    def test_catalogue_is_searched_with_both_final_letter_spellings(self):
        products = {"شاشة": [{"id": 1, "sku": "screen", "name": "شاشة 55"}],
                    "بلوزه": [{"id": 2, "sku": "blouse", "name": "بلوزه سادة"}]}
        for query, expected in (("شاشه", "screen"), ("شاشة", "screen"), ("بلوزة", "blouse"), ("بلوزه", "blouse")):
            with (self.subTest(query=query),
                  patch.object(tenants, "lookup", return_value=self.tenant),
                  patch.object(CatalogClient, "search_products",
                               side_effect=lambda phrase, **options: products.get(phrase, []))):
                response = self.request(query)
            self.assertEqual([row["sku"] for row in response.json()["results"]], [expected])

    def test_hidden_characters_and_punctuation_do_not_hide_products(self):
        products = {"صوبة": [{"id": 1, "sku": "heater", "name": "صوبة غاز"}]}
        for query in ("\u200fصوبة", "صوبة\u200f", "\u2067صوبة\u2069", '"صوبة"', "صُوبةً", "صوبة.", "صوبة؟", "صوبه.", "بدي صوبه،"):
            with (self.subTest(query=ascii(query)),
                  patch.object(tenants, "lookup", return_value=self.tenant),
                  patch.object(CatalogClient, "search_products",
                               side_effect=lambda phrase, **options: products.get(phrase, []))):
                response = self.request(query)
            self.assertEqual([row["sku"] for row in response.json()["results"]], ["heater"])

    def test_monitor_mounts_are_not_screens(self):
        products = [{"id": 1, "sku": "screen", "name": "Smart Screen 55"},
                    {"id": 2, "sku": "mount", "name": "Mobile Monitor Mount"}]
        for query in ("شاشة", "شاشه"):
            with (self.subTest(query=query),
                  patch.object(tenants, "lookup", return_value=self.tenant),
                  patch.object(CatalogClient, "search_products", return_value=products)):
                response = self.request(query)
            self.assertEqual([row["sku"] for row in response.json()["results"]], ["screen"])

    def test_one_failed_language_or_index_keeps_other_results(self):
        self.scroll_payloads.side_effect = RuntimeError("offline")

        def catalogue(phrase, *, limit, locale):
            if locale == "ar":
                raise httpx.ReadTimeout("test")
            return [{"id": 2, "sku": "abaya", "name": "عباية مع حجاب"}]

        with (patch.object(tenants, "lookup", return_value=self.tenant),
              patch.object(CatalogClient, "search_products", side_effect=catalogue)):
            response = self.request("حجاب")
        self.assertEqual([row["sku"] for row in response.json()["results"]], ["abaya"])

    def test_ignored_title_filter_is_rejected_by_reranker(self):
        products = [{"id": 1, "sku": "shirt", "name": "قميص"}]
        alias = text_search.collection_name(self.tenant.ai_tenant_id)
        with (patch.object(tenants, "lookup", return_value=self.tenant),
              patch.object(CatalogClient, "search_products", return_value=products),
              patch.object(CatalogClient, "search_categories", return_value=[]),
              patch.object(qdrant, "collection_info", return_value={"points_count": 1}),
              patch.object(text_search.text_embedding, "embed", side_effect=[[[0.1]], []]),
              patch.object(text_search.text_embedding, "rank", return_value=[0.1]) as rank,
              patch.object(qdrant, "search", return_value=[]) as search):
            response = self.request("ترجمة غير متطابقة", score_threshold=0.92)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"], [])
        rank.assert_called_once_with("ترجمة غير متطابقة", ["قميص"])
        search.assert_called_once_with(alias, [0.1], 24, text_search.TEXT_MIN_SIMILARITY, timeout=4.0, strict=True)
        self.assertNotEqual(text_search.collection_name("a_b"), text_search.collection_name("a-b"))

    def test_catalogue_timeout_before_backfill_with_no_candidates(self):
        with (patch.object(tenants, "lookup", return_value=self.tenant),
              patch.object(CatalogClient, "search_products", side_effect=httpx.ReadTimeout("test")),
              patch.object(CatalogClient, "search_categories", return_value=[]),
              patch.object(qdrant, "collection_info", return_value=None),
              patch.object(text_search.text_embedding, "embed", side_effect=[[[0.1]], []]),
              patch.object(text_search.text_embedding, "rank", return_value=[])):
            response = self.request("بنطال")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"], [])

    def test_ai_category_selection_and_product_ranking_without_text_index(self):
        tv = {"id": 1, "sku": "tv", "name": "تلفزيون SMART"}
        wrong = {"id": 2, "sku": "wrong", "name": "منظف سمارت"}

        def products(phrase, *, limit, locale, category_id=None):
            if category_id == 11:
                return [tv]
            return [wrong] if phrase == "سمارت" else []

        categories = [{"id": 10, "name": "منظفات"}, {"id": 11, "name": "تلفزيونات"}]
        with (patch.object(tenants, "lookup", return_value=self.tenant),
              patch.object(CatalogClient, "search_categories", return_value=categories),
              patch.object(CatalogClient, "search_products", side_effect=products),
              patch.object(qdrant, "collection_info", return_value=None),
              patch.object(text_search.text_embedding, "embed", side_effect=[[[1., 0.]], [[0., 1.], [1., 0.]]]),
              patch.object(text_search.text_embedding, "rank", return_value=[0.1, 0.9])):
            response = self.request("تلفزيون سمارت")
        self.assertEqual(response.status_code, 200)
        self.assertEqual([row["sku"] for row in response.json()["results"]], ["tv"])

    def test_ranking_uses_catalogue_evidence_for_code_only_product(self):
        belt = {"title": "BT-0090", "text_categories": ["أحزمة جلد"],
                "text_document": "BT-0090\nأحزمة جلد\nحزام جلد"}
        wrong = {"title": "منظف جلد"}
        with patch.object(text_search.text_embedding, "rank", side_effect=[[0.01, 0.17], [0.45]]) as rank:
            hits = text_search._rank_candidates(
                [{"payload": belt}, {"payload": wrong}], "leather belt", "احزمة جلد", 0, 6,
            )
        self.assertEqual([hit["payload"]["title"] for hit in hits], ["BT-0090"])
        self.assertEqual(rank.call_args_list, [
            call("احزمة جلد", ["BT-0090", "منظف جلد"]),
            call("احزمة جلد", ["BT-0090 أحزمة جلد حزام جلد"]),
        ])

    def test_wrong_screen_size_is_excluded_before_model_ranking(self):
        hits = [{"payload": {"title": title}} for title in ('65" SMART TV', '50" SMART TV')]
        with patch.object(text_search.text_embedding, "rank", return_value=[0.99]) as rank:
            results = text_search._rank_candidates(hits, "smart TV 50 inch", "smart TV 50 inch", 0, 6)
        self.assertEqual([hit["payload"]["title"] for hit in results], ['50" SMART TV'])
        rank.assert_called_once_with("smart TV 50 inch", ['50" SMART TV'])

    def test_incidental_description_match_cannot_qualify_wrong_product_type(self):
        fan = {"title": "مروحة مع ريموت", "text_document": "مروحة مع ريموت شاشة رقمية"}
        with patch.object(text_search.text_embedding, "rank", return_value=[0.08]) as rank:
            self.assertEqual(text_search._rank_candidates(
                [{"payload": fan}], "ريموت تلفزيون", "ريموت تلفزيون", 0, 6,
            ), [])
        rank.assert_called_once_with("ريموت تلفزيون", ["مروحة مع ريموت"])

    def test_mixed_language_color_uses_canonical_catalogue_spelling(self):
        self.assertEqual(text_search.text_query.catalogue_alias("فستان BLACK"), "فستان أسود")
        self.assertEqual(text_search.text_query.catalogue_alias("a red dress"), "فستان أحمر")

    def test_embedding_failure_is_retryable(self):
        with (patch.object(tenants, "lookup", return_value=self.tenant),
              patch.object(CatalogClient, "search_products", return_value=[]),
              patch.object(qdrant, "collection_info", return_value={"points_count": 1}),
              patch.object(text_search.text_embedding, "embed", side_effect=RuntimeError("offline"))):
            response = self.request("بنطال")
        self.assertEqual(response.status_code, 503)

    def test_unsupported_requirement_is_reported_without_running_search_models(self):
        with (patch.object(tenants, "lookup", return_value=self.tenant),
              patch.object(text_search.text_embedding, "embed") as embed):
            response = self.request("55-inch TV with Dolby Atmos and HDMI")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"], [])
        self.assertEqual(response.json()["requirements_status"], "unverified_requirements")
        self.assertEqual(response.json()["unverified_requirements"], ["dolby atmos"])
        embed.assert_not_called()


class LexiconTests(unittest.TestCase):
    titles = ["جرابات", "جرابين شتوي", "طقم تنورة وجرابات", "جوارب ملونة", "بلوزة مشجرة", "فستان سهرة",
              "بنطلون جينز", "حقيبة كتف", "فيست صوف", "عطر رجالي", "بلد", "TV 50"]

    def found(self, phrase):
        lexicon = text_lexicon.Lexicon(self.titles)
        return {self.titles[position] for position in lexicon.search(phrase)}

    def test_word_forms_find_the_same_products(self):
        socks = set(self.titles[:4])
        cases = {
            "جرابات": socks, "جوارب": socks, "الجرابات": socks,
            "بلايز": {"بلوزة مشجرة"}, "بلوزات": {"بلوزة مشجرة"}, "بلوزه": {"بلوزة مشجرة"},
            "فساتين": {"فستان سهرة"}, "بناطيل": {"بنطلون جينز"}, "حقائب": {"حقيبة كتف"},
            "عطور": {"عطر رجالي"}, "حقائب كتف": {"حقيبة كتف"},
        }
        for phrase, expected in cases.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(self.found(phrase), expected)

    def test_absent_products_return_nothing(self):
        for phrase in ("ثلاجة", "سيارة", "بدلة", "بلوزة شتوي", "60"):
            with self.subTest(phrase=phrase):
                self.assertEqual(self.found(phrase), set())

    def test_similar_words_do_not_match_other_products(self):
        pairs = (("كلور", "كولر"), ("بدلة", "بلد"), ("جبنة", "جنب"), ("فيست", "فستان"), ("عصير", "عصارة"),
                 ("شوفان", "شيفون"), ("كراسي", "كروس"), ("ستائر", "سترة"), ("شورت", "للشوربة"), ("اقلام", "اقسام"),
                 ("ممسحة", "مملحة"), ("سشوار", "سوار"), ("تايمر", "تايجر"),
                 ("شاشه", "شايش"), ("شاشة", "شايش"), ("سهاره", "سياره"), ("قرفة", "قرافة"), ("حلاقة", "حلقة"))
        for query, stored in pairs:
            with self.subTest(query=query, stored=stored):
                self.assertEqual(text_lexicon.Lexicon([stored]).search(query), {})

    def test_exact_words_rank_above_related_forms(self):
        self.assertEqual(text_lexicon.Lexicon(self.titles).ranked("جوارب")[0][0], 3)

    def test_common_store_words_rank_above_rare_lookalikes(self):
        lexicon = text_lexicon.Lexicon(["بليزو شوكولاتة", "طقم مع بلوزة", "بلوزة مشجرة", "بلوزة سادة"])
        self.assertEqual([position for position, _ in lexicon.ranked("بلايز")], [2, 3, 1])

    def test_category_word_does_not_hide_title_matches(self):
        lexicon = text_lexicon.Lexicon(["SH-0400", "قميص رسمي"], ["قمصان", ""])
        self.assertEqual([position for position, _ in lexicon.ranked("قمصان")], [1, 0])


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

    def test_search_reads_all_category_pages_and_fills_product_limit(self):
        def request(url, *, params, **kwargs):
            page = params.get("page", 1)
            data = self.page(page, [1, 2] if page == 1 else [3])
            return httpx.Response(200, json=data, request=httpx.Request("GET", url))

        client = CatalogClient("https://catalog.example/api/v1", "")
        with patch("imagesearch.catalog.httpx.get", side_effect=request):
            self.assertEqual([row["id"] for row in client.search_categories()], [1, 2, 3])
            self.assertEqual([row["id"] for row in client.search_products("فستان", limit=3)], [1, 2, 3])


class TechnicalRequirementsTests(unittest.TestCase):
    def test_negated_feature_rejects_both_presence_and_unknown(self):
        requirements = text_requirements.parse("تلفزيون 65 بوصة بدون رسيفر داخلي")
        self.assertFalse(requirements.matches({"title": 'تلفزيون 65" مع رسيفر داخلي'}))
        self.assertFalse(requirements.matches({"title": 'تلفزيون 65"'}))
        self.assertTrue(requirements.matches({"title": 'تلفزيون 65" بدون رسيفر داخلي'}))

    def test_numeric_limit_preserves_less_than_or_equal_and_product_type(self):
        requirements = text_requirements.parse("تلفزيون مش أكبر من ٥٠ بوصة")
        self.assertTrue(requirements.matches({"title": 'تلفزيون 42"'}))
        self.assertTrue(requirements.matches({"title": 'TV 50"'}))
        self.assertFalse(requirements.matches({"title": 'TV 65"'}))
        self.assertFalse(requirements.matches({"title": 'حمالة شاشة 32-50"'}))

    def test_mixed_language_and_hyphenated_screen_size_use_description(self):
        requirements = text_requirements.parse("LG WebOS 65-inch TV")
        self.assertTrue(requirements.matches({
            "title": 'تلفزيون ميجا 65″',
            "text_document": "نظام ذكي LG WEBOS 4K دقة عالية",
        }))
        self.assertFalse(requirements.matches({
            "title": 'شاشة 65″',
            "text_document": "نظام ANDROID TV",
        }))

    def test_mount_uses_supported_range_instead_of_exact_title_size(self):
        requirements = text_requirements.parse("50-inch wall mount with tilt")
        self.assertTrue(requirements.matches({
            "title": "Fixed TV Wall Mount",
            "text_document": "امكانية التحكم بزاوية ميلان مناسب للشاشات بأحجام بين “65 – “32",
        }))
        self.assertFalse(requirements.matches({
            "title": "حمالة شاشة متحركة",
            "text_document": "زاوية ميلان للشاشات من 23-46 انش",
        }))

    def test_washer_requires_capacity_color_and_inverter(self):
        requirements = text_requirements.parse("washing machine 8kg inverter black")
        self.assertTrue(requirements.matches({
            "title": "غسالةJG80-A212VE 8Kg اسود",
            "text_document": "محرك انفيرتر BLDC",
        }))
        self.assertFalse(requirements.matches({"title": "Black 8kg Inverter Dryer"}))
        self.assertFalse(requirements.matches({"title": "Black 7kg Inverter Washing Machine"}))
        self.assertFalse(requirements.matches({"title": "Black 8kg Washing Machine"}))
        self.assertFalse(requirements.matches({
            "title": "8kg Inverter Washing Machine",
            "text_document": "Double door in black",
        }))

    def test_brand_request_does_not_accept_other_tv_brand(self):
        requirements = text_requirements.parse("سامسونغ تلفزيون 55 بوصة")
        self.assertFalse(requirements.matches({"title": 'Mega TV 55"'}))
        self.assertTrue(requirements.matches({"title": 'Samsung TV 55"'}))

    def test_apparel_checks_product_type_and_requires_both_attributes(self):
        requirements = text_requirements.parse("فستان شتوي أبيض")
        self.assertFalse(requirements.matches({"title": "طقم فازات شتوي أبيض"}))
        self.assertFalse(requirements.matches({"title": "فستان أبيض صيفي"}))
        self.assertTrue(requirements.matches({"title": "فستان شتوي أبيض"}))

    def test_display_in_a_description_of_intent_does_not_set_product_type(self):
        requirements = text_requirements.parse("ماكينة قهوة مع شاشة 4K")
        self.assertEqual(requirements.product_type, "coffee_maker")
        self.assertEqual(requirements.unsupported, ("4k",))

    def test_ranges_exclusive_limits_and_alternatives_have_distinct_meanings(self):
        cases = (
            ("TV between 40 and 50 inches with Android", '43" TV', "Android TV", True),
            ("TV between 40 and 50 inches with Android", '50" TV', "LG WebOS", False),
            ("TV under 50 inches 4K", '50" TV', "4K", False),
            ("TV at least 55 inches 4K", '65" TV', "4K", True),
            ("50 or 65 inch TV with WebOS", '50" TV', "LG WebOS", True),
            ("50 or 65 inch TV with WebOS", '55" TV', "LG WebOS", False),
            ("غسالة أقل من ٨ كيلو انفيرتر", '8kg inverter washer', "", False),
            ("washer at least 8kg with inverter", '10kg inverter washer', "", True),
        )
        for query, title, description, expected in cases:
            with self.subTest(query=query, title=title):
                self.assertIs(text_requirements.parse(query).matches({
                    "title": title, "text_document": description,
                }), expected)

    def test_alternatives_match_separate_red_and_blue_products(self):
        requirements = text_requirements.parse("red or blue dress")
        self.assertTrue(requirements.matches({"title": "فستان أحمر"}))
        self.assertTrue(requirements.matches({"title": "Blue dress"}))
        self.assertFalse(requirements.matches({"title": "White dress"}))
        self.assertFalse(requirements.matches({"title": "فستان مطرز ورد أحمر"}))
        hits = [{"payload": {"title": title}} for title in ("فستان أحمر", "Blue dress", "White dress")]
        with patch.object(text_search.text_embedding, "rank", return_value=[0.8, 0.7]):
            results = text_search._rank_candidates(
                hits, "red or blue dress", "red or blue dress", 0, 6, requirements,
            )
        self.assertEqual([hit["payload"]["title"] for hit in results], ["فستان أحمر", "Blue dress"])

    def test_features_require_positive_or_explicit_negative_evidence(self):
        tv = {"title": '55" 4K TV', "text_document": "3 HDMI ports"}
        self.assertTrue(text_requirements.parse("55-inch 4K TV with HDMI").matches(tv))
        self.assertFalse(text_requirements.parse("55-inch 4K TV without HDMI").matches(tv))
        self.assertFalse(text_requirements.parse("55-inch 4K TV without HDMI").matches({"title": tv["title"]}))
        self.assertFalse(text_requirements.parse("50-inch OLED TV").matches({"title": '50" QLED TV'}))
        self.assertTrue(text_requirements.parse("50-inch QLED TV").matches({"title": '50" QLED TV'}))

    def test_spin_speed_is_checked_independently_of_capacity(self):
        requirements = text_requirements.parse("8 kg black inverter washer with at least 1400 RPM")
        washer = {"title": "8kg black inverter washer"}
        self.assertFalse(requirements.matches({**washer, "text_document": "1200 RPM"}))
        self.assertTrue(requirements.matches({**washer, "text_document": "1400 دورة /دقيقة"}))
        self.assertFalse(requirements.matches({**washer, "text_document": "12000 RPM"}))

    def test_mount_range_requires_full_coverage_and_weight_evidence(self):
        mount = {"title": "TV wall mount", "text_document": "Tilt 32-55 inches. Max load 45 kg"}
        self.assertFalse(text_requirements.parse("wall mount from 32 to 65 inches with tilt").matches(mount))
        self.assertFalse(text_requirements.parse("33-inch tilting wall mount for 50 kg TV").matches(mount))
        self.assertTrue(text_requirements.parse("33-inch tilting wall mount for 40 kg TV").matches(mount))

    def test_three_size_alternatives_preserve_all_values_in_both_languages(self):
        for phrase in ("TV 40 or 43 or 50 inches with Android", "تلفزيون ٤٠ أو ٤٣ أو ٥٠ إنش مع Android"):
            requirements = text_requirements.parse(phrase)
            with self.subTest(phrase=phrase):
                for size in (40, 43, 50, 55):
                    self.assertEqual(
                        requirements.matches({"title": f'{size}" Android TV'}), size != 55,
                    )

    def test_exclusions_apply_inside_a_range_and_inherit_units(self):
        for phrase in (
            "TV 40–65 inches excluding 43 and 55 inches",
            "TV 40–65 inches excluding 43 and 55",
        ):
            requirements = text_requirements.parse(phrase)
            with self.subTest(phrase=phrase):
                for size in (40, 43, 50, 55, 65, 70):
                    self.assertEqual(requirements.matches({"title": f'{size}" TV'}), size in (40, 50, 65))
        requirements = text_requirements.parse("تلفزيون ٥٠ مو ٦٥ بوصة مع WebOS")
        self.assertTrue(requirements.matches({"title": '50" WebOS TV'}))
        self.assertFalse(requirements.matches({"title": '65" WebOS TV'}))

    def test_hdmi_count_is_a_numeric_spec_not_presence(self):
        requirements = text_requirements.parse("55-inch TV with at least 4 HDMI ports")
        for evidence, expected in (
            ("مداخل HDMI ×3", False), ("مداخل HDMI ×4", True),
            ("4 x HDMI Ports", True), ("HDMI Inputs ×4", True),
            ("HDMI 2.1", False), ("HDMI: 2.1", False),
            ("4 HDMI ports; HDMI x3", False),
        ):
            with self.subTest(evidence=evidence):
                self.assertEqual(requirements.matches({"title": '55" TV', "text_document": evidence}), expected)

    def test_or_and_arabic_exclusions_retain_scope(self):
        requirements = text_requirements.parse("washing machine 8 kg with steam or a dryer")
        self.assertTrue(requirements.matches({"title": "8kg steam washer"}))
        self.assertTrue(requirements.matches({"title": "8kg washer with dryer"}))
        self.assertFalse(requirements.matches({"title": "8kg washer"}))
        requirements = text_requirements.parse("غسالة ١٠ كيلو مع بخار وبدون قشاط")
        self.assertTrue(requirements.matches({"title": "غسالة 10kg", "text_document": "بخار محرك بدون قشاط"}))
        self.assertFalse(requirements.matches({"title": "غسالة 10kg", "text_document": "بخار محرك مع قشاط"}))
        self.assertFalse(requirements.matches({"title": "غسالة 10kg", "text_document": "بخار انفيرتر"}))

    def test_shared_unit_keeps_both_comparisons(self):
        requirements = text_requirements.parse("washing machine above 8 and below 12 kg with inverter")
        for kg in (8, 10, 12):
            with self.subTest(kg=kg):
                self.assertEqual(requirements.matches({"title": f"{kg}kg inverter washer"}), kg == 10)

    def test_arabic_mount_request_requires_both_range_bounds(self):
        mount = {"title": "حمالة شاشة", "text_document": "إمكانية إمالة، مقاس بين “65 – “32"}
        self.assertFalse(text_requirements.parse("حمالة شاشة من ٣٠ إلى ٦٥ إنش مع إمالة").matches(mount))
        self.assertTrue(text_requirements.parse("حمالة شاشة من ٣٢ إلى ٦٥ إنش مع إمالة").matches(mount))

    def test_ambiguous_numeric_exclusion_is_reported(self):
        requirements = text_requirements.parse("8 kg washer with 1400 RPM excluding 6")
        self.assertEqual(requirements.unsupported, ("excluding 6",))


if __name__ == "__main__":
    unittest.main()
