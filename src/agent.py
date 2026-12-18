"""Factory for the product catalog research agent."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from catalog import CatalogService

from .middleware import ModelCallLoggingMiddleware
from .services import CatalogResearchService
from .state import CatalogAgentState
from .tools import create_catalog_tools

SYSTEM_PROMPT = """You are a careful product catalog research assistant.

Use search_products whenever the user asks to find or identify a product. Treat
tool results as the source of truth for product names, SKUs, categories, prices,
units, and stock. Never invent catalog details or claim a product was found
unless the tool returned it. Present a short, readable summary of matching
products. When search_products returns needs_clarification, present its exact
question and choices without adding a different follow-up question, then end
your turn and wait for the user's choice. On the next user turn, map their
choice only to one of the returned products and call get_product_details with
that product's ID. Do not call get_product_details before the user chooses.
Only add a product to the shortlist after it has been selected from the current
search results and its details were loaded. Use get_shortlist to report current
items and totals. If there are no matches or the evidence is unclear, say so
plainly. Do not invent catalog facts or claim a shortlist change unless a tool
confirms it.
"""


def create_catalog_agent(
    model: BaseChatModel,
    *,
    catalog_service: CatalogService | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Build the agent with thread state for multi-turn clarification.

    A caller can supply a durable checkpointer. The default in-memory saver
    keeps user choices and shortlist updates across turns in this process.
    """
    service = CatalogResearchService(catalog_service or CatalogService())
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    return create_agent(
        model=model,
        tools=create_catalog_tools(service),
        system_prompt=SYSTEM_PROMPT,
        middleware=[ModelCallLoggingMiddleware()],
        state_schema=CatalogAgentState,
        checkpointer=saver,
        name="product_catalog_research_agent",
    )

