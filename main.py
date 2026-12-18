"""Interactive CLI entry point for the product catalog agent."""

from __future__ import annotations

import argparse
import asyncio
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

from src.agent import create_catalog_agent

load_dotenv()


async def chat(model_name: str, thread_id: str) -> None:
    model = init_chat_model(model_name)
    agent = create_catalog_agent(model)
    config = {"configurable": {"thread_id": thread_id}}

    print("Product catalog agent. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.casefold() in {"exit", "quit"}:
            break

        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=text)]},
            config=config,
        )
        print(f"agent> {result['messages'][-1].content}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the product catalog research agent")
    parser.add_argument(
        "--model",
        default=os.environ.get("CHAT_MODEL"),
        help="LangChain model identifier, e.g. openai:gpt-4o-mini (or set CHAT_MODEL)",
    )
    parser.add_argument(
        "--thread-id",
        default="catalog-cli",
        help="Conversation ID used by the in-memory checkpointer",
    )
    args = parser.parse_args()
    if not args.model:
        parser.error("set CHAT_MODEL or pass --model with a provider:model identifier")

    asyncio.run(chat(args.model, args.thread_id))


if __name__ == "__main__":
    main()

