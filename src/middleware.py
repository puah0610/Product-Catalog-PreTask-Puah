"""Middleware shared by catalog agent model calls."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from time import perf_counter

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse

logger = logging.getLogger(__name__)


class ModelCallLoggingMiddleware(AgentMiddleware):
    """Wrap each model call and log its duration without logging user content."""

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        started = perf_counter()
        try:
            return handler(request)
        finally:
            logger.debug("Catalog agent model call completed in %.3fs", perf_counter() - started)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        started = perf_counter()
        try:
            return await handler(request)
        finally:
            logger.debug("Catalog agent model call completed in %.3fs", perf_counter() - started)

