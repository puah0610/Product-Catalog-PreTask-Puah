"""Compare top-1 retrieval with two explicit scoring configurations."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from catalog import CatalogService  # noqa: E402
from src.services import CatalogResearchService, SearchScoring  # noqa: E402


def _top_choice(result: dict[str, Any]) -> dict[str, Any] | None:
    choices = result.get("choices") or []
    return choices[0] if choices else None


async def evaluate(
    queries: list[dict[str, str]],
    scoring: SearchScoring,
    expected_names: dict[str, str],
) -> tuple[int, list[str]]:
    # A fresh service is deliberately constructed for each run with the
    # supplied scoring object; no module-level/default service is reused.
    service = CatalogResearchService(scoring=scoring)
    if service.scoring != scoring:
        raise RuntimeError("The evaluation scoring config was not applied")

    correct = 0
    failures: list[str] = []
    for row in queries:
        result = await service.search_products(row["query"])
        got = _top_choice(result)
        got_id = str(got["id"]) if got else None
        if got_id == row["expected_id"]:
            correct += 1
            continue

        expected_id = row["expected_id"]
        expected_name = expected_names.get(expected_id, "UNKNOWN PRODUCT")
        got_name = str(got.get("name", "NO MATCH")) if got else "NO MATCH"
        semantic = f"{got.get('semantic_score', 0.0):.4f}" if got else "-"
        keyword = f"{got.get('keyword_score', 0.0):.4f}" if got else "-"
        failures.append(
            f"{row['query']} | {expected_name} [{expected_id}] | "
            f"{got_name} [{got_id or 'NO MATCH'}] | "
            f"semantic_score={semantic} | keyword_score={keyword} | "
            f"status={result['status']}"
        )
    return correct, failures


async def main() -> None:
    query_path = ROOT / "eval" / "queries.json"
    queries = json.loads(query_path.read_text(encoding="utf-8"))
    rows = CatalogService().all_products()
    expected_names = {str(row["id"]): str(row["name"]) for row in rows}

    # Isolate one tuning change: increase the keyword weight from 0.48 to
    # 0.55, lowering semantic weight from 0.52 to 0.45. Other terms stay fixed.
    after = SearchScoring()
    before = replace(after, semantic_weight=0.52, keyword_weight=0.48)

    # Run the tuned configuration first and construct a fresh service so its
    # parameters cannot be masked by the baseline or a cached default.
    for label, scoring in (("after", after), ("before", before)):
        correct, failures = await evaluate(queries, scoring, expected_names)
        print(
            f"{label}: top-1 accuracy {correct}/{len(queries)}; "
            f"semantic_weight={scoring.semantic_weight:.2f}; "
            f"keyword_weight={scoring.keyword_weight:.2f}; "
            f"exact_bonus={scoring.exact_match_bonus:.2f}; "
            f"agreement_bonus={scoring.agreement_bonus:.2f}; "
            f"threshold={scoring.auto_select_threshold:.2f}"
        )
        if failures:
            print("  query | expected | got | component scores | status")
            for failure in failures:
                print("  " + failure)
        else:
            print("  failed queries: none")


if __name__ == "__main__":
    asyncio.run(main())

