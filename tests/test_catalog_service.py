"""Black-box characterization tests for the supplied CatalogService."""

from __future__ import annotations

import asyncio
import time
import unittest

from catalog import CatalogService, ProductNotFound


class CatalogServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CatalogService()

    def test_search_limit_and_offset_slice_the_ranked_results(self) -> None:
        complete = self.service.search("hex bolt", limit=100)
        self.assertGreaterEqual(len(complete), 3)
        self.assertEqual(self.service.search("hex bolt", limit=2), complete[:2])
        self.assertEqual(self.service.search("hex bolt", limit=2, offset=1), complete[1:3])
        self.assertEqual(self.service.search("hex bolt", limit=0), [])
        self.assertEqual(self.service.search("hex bolt", limit=-1), [])

    @unittest.expectedFailure
    def test_category_filter_restricts_results_to_the_requested_category(self) -> None:
        # Expected contract: filtering for a category with no cable products
        # should produce no results. This is an expected failure because the
        # supplied implementation ranks globally and never applies its filter.
        rows = self.service.search("cable", category="Fasteners", limit=100)
        self.assertEqual(rows, [])

    def test_query_matching_ignores_case_and_outer_whitespace(self) -> None:
        expected = self.service.search("hex bolt", limit=10)
        self.assertEqual(self.service.search("  HEX BOLT  ", limit=10), expected)

    def test_product_code_is_searchable_and_ranks_its_product_first(self) -> None:
        rows = self.service.search("FST-HB-M12X50", limit=5)
        self.assertTrue(rows)
        self.assertEqual(rows[0]["id"], "P-0001")

    @unittest.expectedFailure
    def test_search_can_find_a_product_by_its_primary_id(self) -> None:
        # The catalog search index covers name, code, and description, not id.
        rows = self.service.search("P-0061", limit=5)
        self.assertTrue(rows)
        self.assertEqual(rows[0]["id"], "P-0061")

    def test_unknown_product_id_raises_product_not_found(self) -> None:
        with self.assertRaises(ProductNotFound):
            self.service.get_product("P-DOES-NOT-EXIST")

    def test_result_order_is_repeatable(self) -> None:
        first = self.service.search("hex bolt", limit=20)
        second = self.service.search("hex bolt", limit=20)
        self.assertEqual([row["id"] for row in first], [row["id"] for row in second])

    def test_returned_product_dict_is_shared_with_later_calls(self) -> None:
        row = self.service.get_product("P-0001")
        original_name = row["name"]
        row["name"] = "mutation probe"
        self.assertEqual(self.service.get_product("P-0001")["name"], "mutation probe")
        # Restore this test instance so later assertions remain easy to read.
        row["name"] = original_name

    def test_all_products_copies_the_list_but_not_the_product_dicts(self) -> None:
        rows = self.service.all_products()
        original_count = len(rows)
        row = rows[0]
        original_name = row["name"]
        rows.pop()
        self.assertEqual(len(self.service.all_products()), original_count)

        row["name"] = "mutation probe"
        self.assertEqual(self.service.get_product(row["id"])["name"], "mutation probe")
        row["name"] = original_name


class CatalogServiceAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_async_yields_and_reports_concurrent_timing(self) -> None:
        service = CatalogService()
        loop = asyncio.get_running_loop()
        yield_observed = asyncio.Event()
        loop.call_soon(yield_observed.set)
        await service.search_async("hex bolt")
        self.assertTrue(yield_observed.is_set(), "search_async should yield to the event loop")

        call_count = 1_000
        pulse_finished = asyncio.Event()

        async def pulse_once() -> float:
            await asyncio.sleep(0)
            pulse_finished.set()
            return time.perf_counter()

        started = time.perf_counter()
        searches = [
            asyncio.create_task(service.search_async("hex bolt", limit=5))
            for _ in range(call_count)
        ]
        pulse = asyncio.create_task(pulse_once())
        results = await asyncio.gather(*searches)
        pulse_time = await pulse
        concurrent_elapsed = time.perf_counter() - started
        self.assertTrue(pulse_finished.is_set())
        self.assertEqual(len(results), call_count)
        self.assertTrue(all(result and result[0]["id"] == "P-0001" for result in results))

        sequential_started = time.perf_counter()
        for _ in range(call_count):
            await service.search_async("hex bolt", limit=5)
        sequential_elapsed = time.perf_counter() - sequential_started

        # The pulse is queued behind all synchronous search bodies after their
        # initial await. The timing is diagnostic rather than a speed assertion,
        # since this bundled catalog is small and timings vary by machine.
        print(
            "search_async timing: "
            f"{call_count} concurrent={concurrent_elapsed:.4f}s, "
            f"sequential={sequential_elapsed:.4f}s, "
            f"event-loop pulse={pulse_time - started:.4f}s"
        )


class CatalogSearchWrapperTests(unittest.IsolatedAsyncioTestCase):
    async def test_hybrid_service_finds_exact_product_id(self) -> None:
        from src.services import CatalogResearchService

        result = await CatalogResearchService().search_products("P-0061")
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["product"]["id"], "P-0061")

    async def test_hybrid_service_reports_unknown_product_id_as_no_results(self) -> None:
        from src.services import CatalogResearchService

        result = await CatalogResearchService().search_products("P-9999")
        self.assertEqual(result["status"], "no_results")


if __name__ == "__main__":
    unittest.main(verbosity=2)

