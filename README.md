# Product Catalog — starter kit

This repository contains the supplied product catalog starter kit and the
agent implementation built on top of it.

```
data/products.json     63 products, 10 categories
catalog/service.py     the catalog backend your agent calls
eval/queries.json      20 query -> expected product pairs, for section 5
```

## The catalog service

```python
from catalog import CatalogService, ProductNotFound

svc = CatalogService()

svc.search("hex bolt")                        # ranked rows
svc.search("cable", category="Cables & Wiring", limit=5, offset=0)
await svc.search_async("cable")               # same, for async callers
svc.get_product("P-0001")                     # one row, raises ProductNotFound
svc.list_categories()                         # every category in the data
svc.all_products()                            # the whole catalog
```

`search()` ranks on name, code and description with simple keyword overlap.
That is all it does. The hybrid scoring, confidence thresholds and
disambiguation the task asks for are yours to build on top — do not expect this
layer to do them for you.

## Product schema

| field | notes |
|---|---|
| `id` | string, stable, the primary key |
| `code` | the SKU as entered by the merchandising team |
| `name` | the display name |
| `category` | free text |
| `description` | free text, length varies a lot |
| `price` | number, or `null` |
| `currency` | ISO code |
| `uom` | unit of measure — `PCS`, `MTR`, `BOX`, `SET`, `ROL`, `PRS` |
| `stock` | number, or `null` |

## Before you build on it

This is a real catalog export and it is supplied as-is. **Treat
`CatalogService` the way you would treat a third-party API you did not write
and cannot patch:** verify that it does what its signature says before you build
a feature on top of it, and say in your write-up what you verified and how.

Do not edit `data/products.json` or `catalog/service.py`. If something in either
one looks wrong to you, that is a finding — put it in the write-up.

## Requirements

Python 3.10+. The data layer itself has no third-party dependencies; add
whatever your agent needs to your own `requirements.txt`.

## Project layout

```text
catalog/       supplied catalog backend (do not edit)
data/          supplied product data (do not edit)
eval/          fixed queries and top-1 evaluation runner
src/           agent, state, tools, middleware, and catalog research service
tests/         black-box CatalogService characterization tests
main.py        interactive CLI runner
WRITEUP.md     current notes for question (b)
```

The agent uses `create_agent` from `langchain.agents` and exposes four tools:
`search_products`, `get_product_details`, `add_to_shortlist`, and
`get_shortlist`. Search combines local TF-IDF cosine similarity with keyword
matching on names and codes. The initial score is
`0.45 * semantic + 0.55 * keyword + 0.25 * exact_match + 0.10 * agreement`,
capped at 1.0. A unique exact match can auto-select above 0.75; other results
also need a 0.10 lead over the runner-up. The agent uses a custom shortlist
reducer, model-call middleware, and an in-memory checkpointer for multi-turn
clarification and shortlist state.

## Setup and run

Install the agent dependencies with `python -m pip install -r requirements.txt`.
Install the OpenAI model integration separately with
`python -m pip install langchain-openai`. Copy `.env.example` to `.env`, add
your API key to `OPENAI_API_KEY`, then run:

```powershell
python main.py
```

The `.env` file is ignored by Git so your key stays local.

You can also pass `--model` and `--thread-id` to `main.py`. The same thread ID
is used across turns in one process so clarification choices persist. The
default checkpointer is in-memory; provide a durable LangGraph checkpointer if
state must survive process restarts. Tool results omit long product
descriptions where possible and are capped at the pretask's 2,000-character
limit.

Run the fixed-query scorer from the repository root with:

```powershell
python eval/run_eval.py
```

It reports top-1 accuracy and failing query strings before and after the
semantic/keyword weight change. It does not require a chat-model API key.

Run the black-box catalog checks with:

```powershell
python -m unittest discover -s tests -v
```

One expected failure records the ignored category filter in the supplied
backend; the test deliberately does not patch `catalog/service.py`.
