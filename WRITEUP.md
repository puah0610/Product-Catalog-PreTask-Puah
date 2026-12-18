# Product Catalog Research Agent - Write-up

## 1. Hybrid scoring and selection

I use a local TF-IDF cosine score as the semantic channel and a separate
keyword channel over product names and codes. TF-IDF scores overlap across the
query and each candidate's code, name, category, and description. The keyword
score is `1.0` for an exact normalized name, code, or product ID; `0.9` for a
name/code substring; otherwise it is the fraction of query terms found in the
name or code. Description terms do not count in the keyword channel.

The combined confidence is:

`min(1, 0.45 * semantic + 0.55 * keyword + 0.25 * exact + 0.10 * agreement)`

The agreement bonus applies when semantic is at least `0.12` and keyword at
least `0.35`. The keyword channel has slightly more weight because exact
catalog names and SKUs should be strong evidence. A result normally needs
confidence of `0.75` and a lead of `0.10` over the runner-up to auto-select.
A unique exact match can auto-select above the confidence threshold without
the margin. Otherwise, the tool returns up to five choices with its own
clarification question. No candidates produces a friendly no-results message.

These scores are ranking heuristics, not calibrated probabilities. The
compromise is a small, dependency-free and repeatable search that handles shared terms
well, but does not understand synonyms the way embeddings can. Auto-selection
could be wrong when the user gives a vague description, when similar products
differ by a size or rating, when catalog names are duplicated, or when an exact
match is not the product the user intended. The threshold and margin reduce
that risk but cannot remove it.

## 2. CatalogService verification

I added black-box characterization tests in `tests/test_catalog_service.py`
after the first agent implementation and ran them with
`python -m unittest discover -s tests -v`. I am recording that timing
transparently; the supplied backend itself was not changed. The suite ran 12
checks: 10 passed and two expected failures capture backend limitations.

- Limits cap the result count, offsets slice the ranked results, and
  non-positive limits return an empty list. Query matching is case-insensitive
  and ignores leading/trailing whitespace. Repeated searches return the same
  order; inspection shows ties are sorted by product ID after score.
- `FST-HB-M12X50` ranks `P-0001` first. Looking up an unknown ID raises
  `ProductNotFound`. `search()` does not index primary IDs, so searching
  `P-0061` directly fails. The agent service adds an exact-ID candidate; its
  check finds `P-0061` and returns no result for `P-9999`.
- The category argument is ignored. `search("cable", category="Fasteners")`
  returned 13 products, all in `Cables & Wiring`. In the supplied code, a
  filtered local list is created but the global keyword index is searched
  instead. The category test is marked as an expected failure; the agent
  wrapper filters categories locally.
- `get_product()` returns a live product dictionary. `all_products()` returns
  a new list but shares its dictionaries. Mutating a returned row changes
  later reads, so callers should treat catalog rows as read-only.
- The compact JSON for `P-0061` (Gate Valve 50mm) is 3,791 characters; it is
  the only one of 63 rows above the 2,000-character tool-result limit. Search
  results omit descriptions because names, codes, category, price, and stock
  are enough to identify and compare choices. `get_product_details` includes
  the description but truncates it as needed to keep the serialized result
  below the limit. This preserves the fields needed for selection while
  avoiding oversized tool messages.
- `search_async()` awaits `asyncio.sleep(0)` once, then calls synchronous
  `search()` on the event-loop thread. In the latest local run, 1,000 concurrent
  calls took `0.7370 s`, sequential awaits took `0.1658 s`, and an event-loop
  pulse completed after `0.7359 s`. These timings are machine-dependent, but
  they show that the method yields once and then blocks the loop while searches
  run; concurrent calls do not make the backend search work parallel.

The tests and detailed behavior are in `tests/test_catalog_service.py`; two
expected failures make the ignored category filter and unindexed product IDs
visible without patching the supplied service.

## 3. Evaluation

`eval/run_eval.py` compares the same 20 fixed queries with a single weight
change. Before uses semantic/keyword weights `0.52/0.48`; after uses
`0.45/0.55`. Exact-match bonus, agreement bonus, and threshold stay fixed. Each
run constructs a fresh `CatalogResearchService` with its explicit scoring
configuration. The runner prints the effective weights and score components
for each failure.

| Run | Top-1 accuracy | Failed queries |
|---|---:|---|
| Before | 10/20 | armoured cable 6mm; TORQMAX; wd40; elcb; hard hat with vents; rust loosener can; disposable hand protection; fluorescent worker jacket; spike arrestor for switchboard; dynabolt |
| After | 10/20 | armoured cable 6mm; TORQMAX; wd40; elcb; hard hat with vents; rust loosener can; disposable hand protection; fluorescent worker jacket; spike arrestor for switchboard; dynabolt |

The weight adjustment reached the scorer but did not change top-1 results. The
component output suggests follow-up work: some queries get no candidate (for
example `wd40`), while others get weak matches driven by generic words or
similar product specifications.

## 4. Guarding shortlist additions

`search_products` stores the current choices in agent state. `get_product_details`
rejects IDs outside the latest search results (except the already auto-selected
product), then stores the fetched product as `selected_product`.
`add_to_shortlist` requires its ID to equal that selected product's ID. This
blocks an invented ID from being added directly. The system prompt tells the
agent to wait for the user's choice before requesting details.

There is still a gap: the tool checks that a detail request refers to a
returned choice, but it does not independently prove that the user selected
that choice. The prompt currently enforces the wait. A stricter version would
record an explicit user-confirmed choice in state and require that confirmation
before `get_product_details` can authorize a shortlist addition.

## 5. Improvement with more time

I would improve candidate generation and confidence calibration first. In
particular, normalize SKU punctuation and common product aliases, suppress
generic description words, and set a minimum useful score before returning a
candidate. Then compare the changed behavior against the fixed evaluation set,
including which specific misses were corrected and which new errors appeared.
