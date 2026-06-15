# Claude Code Build Prompt — Multimodal Product Catalogue Intelligence

> Paste this whole file into Claude Code as the task. It is self-contained.
> Scope note: this is a college project. Keep it simple and cheap — small models, small fixtures, no premature scaling. Don't gold-plate.

---

## 0. Mission

Build a **multimodal product search system** as a set of cooperating agents. A customer can search by text, by image, or both; the system extracts product attributes from images, auto-writes product descriptions, and tracks search analytics to surface catalogue gaps.

Build it, then **run an end-to-end smoke test suite that hits the real OpenAI API** and prints a measured pass/fail report. Do not declare success until the smoke suite passes on real calls.

---

## 1. Hard constraints

- **Chat + vision model:** `gpt-4o-mini` (vision-capable, cheap — used for attribute extraction, descriptions, query-intent parsing, routing). Do **not** use flagship models (no gpt-5.x, no o-series) — cost discipline matters here.
- **Embeddings:** `text-embedding-3-small` (text-only, 1536-dim; set the dim in `config.py`).
- **SDK:** the official `openai` Python SDK. `from openai import OpenAI`; `client = OpenAI()` reads `OPENAI_API_KEY` from the env automatically.
  - Chat/vision: `client.chat.completions.create(model="gpt-4o-mini", messages=[...])`. Pass an image as a content part: `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<b64>"}}`.
  - Structured output: use `response_format={"type": "json_schema", ...}` (or the SDK's `client.chat.completions.parse(..., response_format=PydanticModel)` helper) so JSON parsing never relies on regex.
  - Embeddings: `client.embeddings.create(model="text-embedding-3-small", input=text)` → `resp.data[0].embedding`.
- **Auth:** `OPENAI_API_KEY` from environment (`.env` via python-dotenv). Never hardcode a key. If it's missing, fail loudly with a clear message.
- **Centralise model strings** in one `config.py`. Before building anything, do one real sanity call to confirm `gpt-4o-mini` and `text-embedding-3-small` resolve. If either 404s, check `https://platform.openai.com/docs/models` and adjust `config.py` only.
- **Honesty (non-negotiable):** smoke tests report *measured* numbers — real latency, real top-k hits on the fixture set. Never hardcode an "expected" result to make a test pass. If a feature is weak or fails, the report says so. A truthful FAIL beats a green lie.

---

## 2. Architecture — the application is multi-agent

```
                         ┌─────────────────────────┐
   request (text /       │   OrchestratorAgent      │  gpt-4o-mini
   image / both) ───────▶│  - classify intent       │  for intent parsing
                         │  - route to specialist   │  + conversational state
                         └───────────┬──────────────┘
              ┌──────────────┬───────┴───────┬──────────────┐
              ▼              ▼               ▼              ▼
      TextSearchAgent  ImageSearchAgent  MultimodalAgent  AnalyticsAgent
              │              │               │              │
              └──────────────┴───────┬───────┘              │
                                     ▼                       │
                            shared VectorIndex ◀─────────────┘
                                     ▲
              ┌──────────────────────┴──────────────────────┐
        AttributeExtractionAgent                   DescriptionAgent
        (gpt-4o-mini vision)                       (gpt-4o-mini vision)
                          used at ingest to enrich the catalogue
```

**Key consequence of text-only embeddings:** there is exactly one vector space — text. Every product has a single `vector` built from `title + category + attributes + description`. A query *image* is turned into text first (caption + attributes via `gpt-4o-mini` vision), then embedded and matched against the same product vectors. This is "describe-then-embed" and it's the only embedding path — no separate image vectors.

**Agent contracts** — each agent is a class with a single typed `run(...)` method and no hidden global state. Pydantic models for all inputs/outputs.

1. **OrchestratorAgent** — Input: `{text?, image?, session_id}`. Classifies intent (text-only / image-only / combined / refinement) and dispatches. Holds per-session conversation state so "now show me cheaper ones in blue" refines the previous query. Logs every request to the AnalyticsAgent. Returns ranked `ProductMatch[]`.
2. **TextSearchAgent** — Semantic search. Uses `gpt-4o-mini` with **structured output** to parse the NL query into `{semantic_query, category?, filters:{colour?,material?,style?,price_range?...}}`. Embeds `semantic_query`, cosine-ranks against catalogue vectors, then applies hard filters + category navigation. Returns ranked matches with scores.
3. **ImageSearchAgent** — Runs the query image through `gpt-4o-mini` vision → caption + attributes, embeds that text, cosine-ranks against catalogue vectors. Returns ranked matches.
4. **MultimodalSearchAgent** — Takes image **and** text. Captions the image, then fuses with the text query (default: concatenate "user wants: {text}. Image shows: {caption}" into one enriched query, or weighted-mean the two embeddings — `w_text` configurable, start 0.5/0.5), embeds, cosine-ranks, and overlays any hard attribute filters parsed from the text. Result must reflect *both* the visual style and the described attributes.
5. **AttributeExtractionAgent** — `gpt-4o-mini` vision → strict JSON `{colour, style, material, shape, plus any salient extras}` via structured output. Used at ingest to tag every catalogue product, and on-demand for query images.
6. **DescriptionAgent** — `gpt-4o-mini` vision → a 1–3 sentence natural-language product description that mentions the key extracted attributes. Used at ingest for products with missing/poor descriptions.
7. **AnalyticsAgent** — Logs every query (text/image/both), result count, latency, and click events to a local store (SQLite or JSONL). Computes: total queries, **zero-result rate**, **abandonment rate** (query with no click within session), **click-through rate**, and **catalogue gaps** = clusters of zero-result / high-abandonment queries (embed the failed queries, group nearest neighbours). Exposes `report()` returning a structured summary.

**Shared services**
- `OpenAIClient` wrapper: single client, retry with backoff on 429/5xx, helper methods `chat(...)`, `vision(...)`, `embed(...)`, `structured(...)`. All model strings come from `config.py`.
- `Product` model: `{id, title, category, attributes, description, image_path, vector}`.
- `VectorIndex`: for this scale use in-memory numpy cosine (normalise vectors once, dot product) with persistence to disk (npz/pickle). Wrap behind an interface so it *could* be swapped for Chroma/sqlite-vec later — leave that as a `# REVISIT` comment, don't build it.

---

## 3. Tech stack & layout

- Python 3.11+, `openai`, `pydantic`, `numpy`, `pillow`, `python-dotenv`, `pytest`, `rich` (for the smoke report). FastAPI is **optional** and only if cheap — a thin `/search` endpoint is nice-to-have, not required.

```
catalogue_intel/
  config.py                # model strings, weights, paths, embed dim
  openai_client.py         # SDK wrapper + retry
  models.py                # pydantic models (Product, ProductMatch, ...)
  vector_index.py          # numpy cosine index + persistence
  agents/
    orchestrator.py
    text_search.py
    image_search.py
    multimodal_search.py
    attribute_extraction.py
    description.py
    analytics.py
  ingest.py                # build catalogue: enrich + embed + persist
  fixtures/
    catalogue/             # ~12–15 tiny product images across 3–4 categories
    queries/               # a few held-out query images (NOT in catalogue)
    manifest.json          # id, title, category, image filename, expected_category
  smoke/
    run_smoke.py           # one-command E2E runner, prints rich report
  README.md
  .env.example             # OPENAI_API_KEY=
  Makefile                 # make install / make ingest / make smoke
```

---

## 4. Fixtures (you create these)

Bundle a **small** fixture catalogue so the suite is reproducible: ~12–15 product images spanning 3–4 categories (e.g. chairs, lamps, sofas, tables). Use freely-usable/public-domain or simple generated placeholder images — keep them small. Add 3–4 **held-out query images** that are *not* in the catalogue (e.g. a different chair photo) plus their `expected_category`. Record everything in `manifest.json`. The smoke suite reads only from fixtures — no network image fetching at test time.

---

## 5. How to build it (use subagents)

Build the components **in parallel with subagents**, then integrate:

1. **First, serially:** scaffold the repo, `config.py`, `models.py`, `openai_client.py`, and the fixtures. Do one real sanity call to confirm `gpt-4o-mini` and `text-embedding-3-small` resolve. Everything downstream depends on these — get them solid before fanning out.
2. **Then fan out** — spawn one subagent per specialist agent (`text_search`, `image_search`, `multimodal_search`, `attribute_extraction`, `description`, `analytics`), each given: the shared `models.py` contracts, the `OpenAIClient` interface, and its §2 spec. Each subagent writes its agent module + a tiny unit check.
3. **Integrate:** write `orchestrator.py` and `ingest.py` yourself once the specialists land, wiring them through the shared `VectorIndex`.
4. **Finally:** write `smoke/run_smoke.py` and iterate until it passes on real calls.

Keep the agent interface identical across subagents so integration is mechanical.

---

## 6. Embedding strategy

Only one path here, because OpenAI embeddings are **text-only**: **describe-then-embed**.

- At ingest: `AttributeExtractionAgent` + `DescriptionAgent` turn each product image into attributes + a description; embed `title + category + attributes + description` with `text-embedding-3-small`; store one `vector` per product.
- At query time (image or combined): caption the query image with `gpt-4o-mini` vision, then embed that text and search the same space.

Be honest in the README about what this means: image search is **semantic/caption-based** matching, not pixel-level visual similarity. That's the correct, cheap choice for this project — note pixel-level CLIP/SigLIP as a `# REVISIT` only, don't build it.

---

## 7. Smoke tests — end-to-end, one command, real numbers

`make smoke` runs `smoke/run_smoke.py`, which ingests the fixture catalogue, exercises every feature against the **real** OpenAI API, and prints a `rich` table of `PASS/FAIL`, the measured value, and per-step latency. Exit non-zero if any required test fails.

Required tests:

| # | Test | Assertion (measured, not hardcoded) |
|---|------|------------------------------------|
| 1 | **Ingest** | Every fixture product ends with non-empty attributes, a non-empty description, and a non-null vector of the configured dim. |
| 2 | **Text search** | Query `"comfortable blue office chair"` returns ranked, non-empty results; top result's category == chairs. Report top-3 ids + scores. |
| 3 | **Image search** | For each held-out query image, top-1 match category == `expected_category` from the manifest. Report top-k accuracy across the held-out set. |
| 4 | **Combined** | A held-out chair image + text `"in red leather"` returns results whose top hit is a chair AND whose result attributes reflect red/leather more than the image-only run does. Report the delta. |
| 5 | **Attribute extraction** | On a query image, output JSON has non-empty `colour`, `style`, `material`, `shape`. |
| 6 | **Description** | Description is non-empty, 1–3 sentences, and mentions ≥1 extracted attribute. |
| 7 | **Analytics** | Run a scripted session including one deliberate zero-result query and one click. `report()` shows correct zero-result count, abandonment rate, CTR, and ≥1 catalogue-gap entry derived from the failed query. |
| 8 | **Routing** | Orchestrator routes text-only→TextSearchAgent, image-only→ImageSearchAgent, both→MultimodalSearchAgent. Assert the dispatched agent name for each. |

The report header must print: model strings in use, total OpenAI calls made, and total wall-clock. Provide `SMOKE_OFFLINE=1` to run with a stubbed `OpenAIClient` for fast structural checks — but the default `make smoke` MUST hit the real API, because that is the actual end-to-end test.

---

## 8. Definition of done

- `make install && make ingest && make smoke` works from a clean clone given only `OPENAI_API_KEY`.
- All 8 smoke tests pass on real calls, with measured numbers printed.
- README documents: setup, the describe-then-embed approach and its honest limitation, the agent architecture (paste the §2 diagram), and a one-line summary of the latest smoke run's real numbers.
- No hardcoded keys, no fabricated results, model strings only in `config.py`.

Start with §5 step 1. Confirm the two model strings resolve with one real call before building anything else, then fan out.