"""LangChain tool definitions for the product catalog research agent."""

from __future__ import annotations

import json
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from .services import CatalogResearchService, ProductNotFound
from .state import CatalogAgentState

MAX_TOOL_RESULT_CHARS = 2_000


def _compact_product(row: dict[str, Any]) -> dict[str, Any]:
    """Keep the fields needed to identify a product; omit long descriptions."""
    return {
        key: row.get(key)
        for key in ("id", "code", "name", "category", "price", "currency", "uom", "stock")
        if key in row
    }


def _bounded_json(payload: dict[str, Any], *, limit: int = MAX_TOOL_RESULT_CHARS) -> str:
    """Return valid JSON within the tool-result character limit."""
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    rows = payload.get("choices", payload.get("items"))
    truncation_key = "choices_truncated" if "choices" in payload else "items_truncated"
    while len(serialized) > limit and isinstance(rows, list) and rows:
        rows.pop()
        payload[truncation_key] = True
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) > limit:
        payload = {
            "status": "error",
            "message": "The result was too large to return. Please narrow the request.",
        }
        serialized = json.dumps(payload, separators=(",", ":"))
    return serialized


def create_catalog_tools(service: CatalogResearchService) -> list[Any]:
    """Bind the four public tools to one catalog research service."""

    @tool
    async def search_products(
        query: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        category: str | None = None,
    ) -> Command:
        """Find products by name or description using hybrid ranking.

        A confident unique result is selected automatically. For uncertain
        matches, this tool returns both the choices and the question to ask.
        """
        result = await service.search_products(query, category=category)
        status = result["status"]
        choices = result.get("choices", [])

        if status == "selected":
            product = result["product"]
            response = {
                "status": "selected",
                "confidence": result["confidence"],
                "product": {
                    **_compact_product(product),
                    "confidence": result["confidence"],
                },
            }
            selected_product = _compact_product(product)
            state_choices = [selected_product]
        elif status == "needs_clarification":
            response = {
                "status": status,
                "question": result["question"],
                "choices": [
                    {**_compact_product(item), "confidence": item["confidence"]}
                    for item in choices
                ],
            }
            selected_product = None
            state_choices = [_compact_product(item) for item in choices]
        else:
            response = {"status": "no_results", "message": result["message"]}
            selected_product = None
            state_choices = []

        return Command(
            update={
                "selected_product": selected_product,
                "search_results": state_choices,
                "messages": [
                    ToolMessage(_bounded_json(response), tool_call_id=tool_call_id)
                ],
            }
        )

    @tool
    def get_product_details(
        product_id: str,
        state: Annotated[CatalogAgentState, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        """Get full price, stock, and description details for one search result."""
        product_id = product_id.strip()
        allowed_ids = {
            str(item.get("id"))
            for item in (state.get("search_results") or [])
            if item.get("id") is not None
        }
        selected_id = str((state.get("selected_product") or {}).get("id", ""))
        if product_id not in allowed_ids and product_id != selected_id:
            result = {
                "status": "not_in_search_results",
                "message": "Choose a product from the latest search results before requesting its details.",
            }
            return Command(
                update={
                    "selected_product": None,
                    "messages": [
                        ToolMessage(_bounded_json(result), tool_call_id=tool_call_id)
                    ],
                }
            )

        try:
            product = service.get_product(product_id)
        except ProductNotFound:
            result = {
                "status": "not_found",
                "message": f"I couldn't find product ID {product_id!r}. Search again or check the ID.",
            }
            return Command(
                update={
                    "selected_product": None,
                    "messages": [
                        ToolMessage(_bounded_json(result), tool_call_id=tool_call_id)
                    ],
                }
            )

        detail = dict(product)
        original_description = str(detail.get("description") or "")
        detail["description"] = original_description[:800] + (
            "…" if len(original_description) > 800 else ""
        )
        result = {"status": "ok", "product": detail}
        message = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        while len(message) > MAX_TOOL_RESULT_CHARS and detail["description"]:
            detail["description"] = detail["description"][:-200]
            result["product"] = detail
            message = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        if len(message) > MAX_TOOL_RESULT_CHARS:
            message = _bounded_json(
                {"status": "error", "message": "Product details were too large to return."}
            )

        return Command(
            update={
                "selected_product": _compact_product(product),
                "messages": [ToolMessage(message, tool_call_id=tool_call_id)],
            }
        )

    @tool
    def add_to_shortlist(
        product_id: str,
        quantity: int,
        state: Annotated[CatalogAgentState, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command | dict[str, Any]:
        """Add the currently selected product to the shortlist."""
        if isinstance(quantity, bool) or quantity <= 0:
            return {
                "status": "invalid_quantity",
                "message": "Quantity must be a positive whole number.",
            }

        selected = state.get("selected_product") or {}
        if str(selected.get("id", "")) != product_id.strip():
            return {
                "status": "product_not_selected",
                "message": "Select a product from search results and load its details before adding it.",
            }
        item = {
            key: selected.get(key)
            for key in ("id", "code", "name", "price", "currency", "uom")
            if key in selected
        }
        item["quantity"] = quantity
        result = {"status": "added", "product": item}
        return Command(
            update={
                "shortlist": [item],
                "messages": [
                    ToolMessage(_bounded_json(result), tool_call_id=tool_call_id)
                ],
            }
        )

    @tool
    def get_shortlist(
        state: Annotated[CatalogAgentState, InjectedState],
    ) -> dict[str, Any]:
        """Show the current shortlist and its running total from agent state."""
        items = state.get("shortlist") or []
        totals: dict[str, float] = {}
        for item in items:
            if item.get("price") is None:
                continue
            currency = str(item.get("currency") or "unknown")
            totals[currency] = totals.get(currency, 0.0) + float(item["price"]) * int(
                item.get("quantity", 1)
            )

        if len(totals) == 1:
            currency, amount = next(iter(totals.items()))
            total: float | dict[str, float] | None = round(amount, 2)
            total_currency: str | None = currency
        else:
            total = (
                {currency: round(amount, 2) for currency, amount in sorted(totals.items())}
                if totals
                else None
            )
            total_currency = None

        return json.loads(
            _bounded_json(
                {
                    "status": "ok",
                    "items": [dict(item) for item in items],
                    "total_item_count": len(items),
                    "running_total": total,
                    "currency": total_currency,
                    "note": "Items without a catalog price are excluded from the running total.",
                }
            )
        )

    return [search_products, get_product_details, add_to_shortlist, get_shortlist]

