"""Agent state and reducers for the product catalog assistant."""

from __future__ import annotations

from typing import Annotated, Any

from langchain.agents.middleware import AgentState as LangChainAgentState


def add_shortlist_items(
    current: list[dict[str, Any]] | None,
    update: list[dict[str, Any]] | dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Merge shortlist changes, summing quantities by product id.

    A replacement update has the shape ``{"replace": True, "items": [...]}``.
    It resets the shortlist before the supplied items are added.
    """
    if isinstance(update, dict):
        replace = bool(update.get("replace"))
        incoming = update.get("items", [])
    else:
        replace = False
        incoming = update or []

    merged: dict[str, dict[str, Any]] = {}
    if not replace:
        for item in current or []:
            product_id = item.get("id")
            if product_id is not None:
                merged[str(product_id)] = dict(item)

    for item in incoming:
        product_id = item.get("id")
        if product_id is None:
            continue
        key = str(product_id)
        quantity = item.get("quantity", 1)
        if key in merged:
            merged[key]["quantity"] = merged[key].get("quantity", 1) + quantity
        else:
            merged[key] = {**item, "quantity": quantity}

    return list(merged.values())


def replace_search_results(
    _current: list[dict[str, Any]] | None,
    update: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Replace the previous search choices with the newest search results."""
    return list(update or [])


class CatalogAgentState(LangChainAgentState, total=False):
    """LangChain agent state plus catalog-specific working state."""

    selected_product: dict[str, Any] | None
    shortlist: Annotated[list[dict[str, Any]] | None, add_shortlist_items]
    search_results: Annotated[list[dict[str, Any]], replace_search_results]

