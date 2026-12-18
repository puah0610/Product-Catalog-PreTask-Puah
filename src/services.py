"""Catalog service adapter and hybrid product search scoring."""

from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from catalog import CatalogService, ProductNotFound

SEMANTIC_WEIGHT = 0.45
KEYWORD_WEIGHT = 0.55
EXACT_MATCH_BONUS = 0.25
STRATEGY_AGREEMENT_BONUS = 0.10
AUTO_SELECT_THRESHOLD = 0.75
MAX_CHOICES = 5
_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class SearchScoring:
    """Weights and decision thresholds used by hybrid product search."""

    semantic_weight: float = 0.45
    keyword_weight: float = 0.55
    exact_match_bonus: float = 0.25
    agreement_bonus: float = 0.10
    auto_select_threshold: float = 0.75
    auto_select_margin: float = 0.10


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


def _semantic_scores(
    query: str,
    rows: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
) -> dict[str, float]:
    """Calculate TF-IDF cosine similarity over the full catalog corpus."""
    query_terms = Counter(_tokens(query))
    if not query_terms:
        return {}
    documents = [
        _tokens(
            f"{item.get('code', '')} {item.get('name', '')} "
            f"{item.get('category', '')} {item.get('description', '')}"
        )
        for item in corpus
    ]
    document_frequency = Counter(term for terms in documents for term in set(terms))
    total_docs = max(1, len(documents))

    def vector(terms: Counter[str]) -> dict[str, float]:
        return {
            term: frequency
            * (math.log((total_docs + 1) / (document_frequency.get(term, 0) + 1)) + 1.0)
            for term, frequency in terms.items()
        }

    query_vector = vector(query_terms)
    query_norm = math.sqrt(sum(weight * weight for weight in query_vector.values()))
    if not query_norm:
        return {}

    scores: dict[str, float] = {}
    for row in rows:
        row_terms = Counter(
            _tokens(
                f"{row.get('code', '')} {row.get('name', '')} "
                f"{row.get('category', '')} {row.get('description', '')}"
            )
        )
        row_vector = vector(row_terms)
        dot = sum(weight * row_vector.get(term, 0.0) for term, weight in query_vector.items())
        row_norm = math.sqrt(sum(weight * weight for weight in row_vector.values()))
        row_id = str(row.get("id", ""))
        scores[row_id] = dot / (query_norm * row_norm) if row_norm else 0.0
    return scores


def _keyword_score(query: str, row: dict[str, Any]) -> tuple[float, bool]:
    """Score exact, substring, or token matches on the name and product code."""
    query_normalized = " ".join(_tokens(query))
    name = " ".join(_tokens(str(row.get("name", ""))))
    code = " ".join(_tokens(str(row.get("code", ""))))
    product_id = " ".join(_tokens(str(row.get("id", ""))))
    exact = bool(query_normalized) and query_normalized in {name, code, product_id}
    if exact:
        return 1.0, True
    if query_normalized and (query_normalized in name or query_normalized in code):
        return 0.9, False

    query_terms = set(_tokens(query))
    if not query_terms:
        return 0.0, False
    identity_terms = set(_tokens(f"{row.get('name', '')} {row.get('code', '')}"))
    return len(query_terms & identity_terms) / len(query_terms), False


def _rank_products(
    query: str,
    candidates: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
    scoring: SearchScoring,
) -> list[dict[str, Any]]:
    semantic_scores = _semantic_scores(query, candidates, corpus)
    ranked: list[dict[str, Any]] = []
    for row in candidates:
        semantic = semantic_scores.get(str(row.get("id", "")), 0.0)
        keyword, exact = _keyword_score(query, row)
        agreement = semantic >= 0.12 and keyword >= 0.35
        confidence = scoring.semantic_weight * semantic + scoring.keyword_weight * keyword
        if exact:
            confidence += scoring.exact_match_bonus
        if agreement:
            confidence += scoring.agreement_bonus
        confidence = min(1.0, confidence)
        if confidence > 0:
            ranked.append(
                {
                    **row,
                    "confidence": round(confidence, 4),
                    "semantic_score": round(semantic, 4),
                    "keyword_score": round(keyword, 4),
                    "exact_match": exact,
                    "strategies_agree": agreement,
                }
            )
    ranked.sort(key=lambda item: (-item["confidence"], str(item.get("id", ""))))
    return ranked


class CatalogResearchService:
    """Own catalog access and the scoring/selection policy above the backend."""

    def __init__(
        self,
        catalog: CatalogService | None = None,
        *,
        scoring: SearchScoring | None = None,
    ) -> None:
        self.catalog = catalog or CatalogService()
        self.scoring = scoring or SearchScoring()

    async def search_products(
        self,
        query: str,
        *,
        category: str | None = None,
    ) -> dict[str, Any]:
        query = query.strip()[:240]
        if not query:
            return {
                "status": "no_results",
                "message": "Enter a product name, SKU, or a few descriptive words.",
                "choices": [],
            }

        all_rows = await asyncio.to_thread(self.catalog.all_products)
        # Use the catalog's async lookup for candidate retrieval; recalculate
        # both ranking channels here so their scoring stays explicit.
        candidates = await self.catalog.search_async(query, limit=len(all_rows))
        # The supplied CatalogService does not index its primary-key `id`
        # field. Add an exact ID hit so users can search by IDs such as P-0061.
        normalized_query = " ".join(_tokens(query))
        exact_id_rows = [
            row
            for row in all_rows
            if " ".join(_tokens(str(row.get("id", "")))) == normalized_query
        ]
        candidate_ids = {str(row.get("id")) for row in candidates}
        candidates.extend(
            row for row in exact_id_rows if str(row.get("id")) not in candidate_ids
        )
        if category:
            # CatalogService currently ignores its category argument, so apply
            # the requested category locally without modifying the starter kit.
            candidates = [row for row in candidates if row.get("category") == category]

        ranked = _rank_products(query, candidates, all_rows, self.scoring)
        choices = ranked[:MAX_CHOICES]
        selected = None
        if choices:
            margin = choices[0]["confidence"] - (
                choices[1]["confidence"] if len(choices) > 1 else 0.0
            )
            unique_exact = (
                choices[0]["exact_match"]
                and sum(item["exact_match"] for item in ranked) == 1
            )
            if choices[0]["confidence"] >= self.scoring.auto_select_threshold and (
                unique_exact or margin >= self.scoring.auto_select_margin
            ):
                selected = choices[0]

        if selected:
            return {
                "status": "selected",
                "confidence": selected["confidence"],
                "product": selected,
                "choices": [selected],
            }
        if choices:
            return {
                "status": "needs_clarification",
                "question": "Which of these products do you mean? Reply with the product name or SKU.",
                "choices": choices,
            }
        return {
            "status": "no_results",
            "message": "I couldn't find a close match. Try a product type, SKU, or broader description.",
            "choices": [],
        }

    def get_product(self, product_id: str) -> dict[str, Any]:
        """Return a catalog row or raise the backend's ProductNotFound error."""
        return self.catalog.get_product(product_id)


__all__ = ["CatalogResearchService", "ProductNotFound", "SearchScoring"]

