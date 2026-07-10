# CSV Chat Analyst

Chat with multiple CSV files at once and get answers as natural language, charts, or both. Upload your data, ask questions in plain English, and receive **exact, auditable** results — not plausible-sounding approximations.

The whole system is built around one decision, explained first because everything else follows from it.

---

## The core decision: compute, don't retrieve

The obvious way to build "chat with your data" is RAG — embed the rows into a vector store and retrieve the ones that look relevant to the question. **For analytical questions over structured data, that is the wrong primitive.**

You cannot compute *"total revenue last year"* or *"the monthly sales trend"* by fetching semantically similar rows. Aggregations, filters, and trends require *computation over the whole dataset*, not retrieval of a few similar chunks. RAG here produces answers that sound right and are quietly wrong.

So this system never embeds the data. Instead:

> **The LLM plans; the data engine computes.**
> Each question is translated into a small pandas program, which runs deterministically on the real data. The number is correct by construction — it was *computed*, not guessed.

This single stance is what makes the answers trustworthy, and it shapes every subsystem below.

---

## How it works

A question flows through a short, explicit pipeline:

```
                        ┌─────────────────────────────────────────────┐
   upload CSVs  ─────▶  │  DATA UNDERSTANDING LAYER                    │
                        │  clean → semantic schema profile → join graph│
                        └─────────────────────────────────────────────┘
                                          │  (schema, not embeddings)
   question ──▶  ORCHESTRATOR ────────────┼──────────────────────────────────▶ answer
                    │                      ▼
                    │   ①  PLAN     schema + intent + conversation context → pandas
                    │   ②  EXECUTE  run pandas deterministically (sandboxed)
                    │   ③  VERIFY   sanity checks + conditional intent-alignment "drone"
                    │   ④  NARRATE  grounded sentence (cites only computed figures)
                    │   ⑤  CHART    tidy result → chart spec (frontend draws it)
                    │
              conversation memory  +  execution-plan cache
```

**1. Data Understanding Layer** (`core/ingestion.py`, `core/profiling.py`)
On upload, each file is cleaned (types inferred, currency/thousands separators stripped, missing values *reported not dropped*) and profiled into a structured **semantic schema**: every column's type, distribution, and inferred *role* (date, measure, category, id, boolean, text). It then builds a small **join graph** — which columns relate across files — which is what lets the system answer questions that span multiple CSVs. This is exact, structured metadata a machine reasons over precisely; it is the opposite of fuzzy retrieval.

**2. Planner** (`core/planner.py`)
The one probabilistic step. It reads the *schema* (what the data is), the *intent* (what the user wants), and the *conversation context* (what a follow-up like "break it down by category" refers to), and emits pandas. It sees the data's **shape, never its rows**.

**3. Executor** (`core/executor.py`)
Runs the generated pandas in a restricted sandbox. This is why answers are exact — the figure is produced by running real code on real data. If the code errors, the system **feeds the error back to the planner and repairs it once** before giving up, so a first-attempt mistake (a bad join, a stray typo) self-corrects instead of failing.

**4. Verifier** (`core/verifier.py`)
Correctness is split into two stages. The *number* is deterministic — correct by construction — so verification does **not** re-check arithmetic (an LLM cannot verify a figure by inspection; that would be theatre). It guards the two places error can actually enter:
  - **Deterministic sanity checks** (always run, free): empty result? all-NaN? shape mismatched to the promised response type?
  - **Intent alignment** — a *conditional* LLM pass: does the code answer the question that was asked (right columns, filters, window)? It only fires when it's worth it — multi-file, filtered, or low-confidence plans — a cost-aware design.

**5. Narrator** (`core/narrator.py`)
Turns the computed result into a sentence. It is given **only the result** and told to cite nothing that isn't in it, so it cannot introduce a hallucinated number.

**Cross-cutting:** a lightweight **conversation memory** (`core/conversation.py`) carries prior turns and referenced entities so follow-ups resolve; an **execution-plan cache** (`core/plan_cache.py`) keys on the *structural schema hash + normalised intent* so a recurring question reuses a proven plan instead of re-hitting the model — the expensive step is amortised, the cheap compute always runs fresh.

---

## Project structure

```
backend/                 FastAPI + pandas
  app/
    core/
      ingestion.py       clean CSVs → typed dataframes
      profiling.py       semantic schema profile + cross-file join graph  ← data understanding
      planner.py         NL + schema + context → pandas (structured LLM)
      executor.py        sandboxed deterministic pandas execution
      verifier.py        sanity checks + conditional intent-alignment drone
      narrator.py        grounded natural-language answer
      charting.py        result → chart spec
      plan_cache.py      schema-shape + intent execution-plan cache
      conversation.py    multi-turn memory (working memory + entities)
      orchestrator.py    coordinates the pipeline
    llm/client.py        provider-abstracted LLM client (Claude by default)
    main.py              HTTP API
  scripts/smoke_test.py  deterministic end-to-end test (no API key needed)
frontend/                Next.js + React + Recharts
sample_data/             two related CSVs (sales.csv, regions.csv)
docker-compose.yml
```

---

## Setup & run

**Prerequisites:** Python 3.11+, Node 18+, and an Anthropic API key.

### Backend
```bash
cd backend
python -m venv .venv && source .venv/Scripts/activate   # (Windows Git Bash; use .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
cp .env.example .env         # then add your ANTHROPIC_API_KEY
uvicorn app.main:app --reload --port 8000
```

Validate the deterministic core without a key:
```bash
python scripts/smoke_test.py
```

### Frontend
```bash
cd frontend
npm install
cp .env.local.example .env.local
npm run dev                  # http://localhost:3000
```

### Docker (both services)
```bash
export ANTHROPIC_API_KEY=sk-ant-...
docker compose up --build
```

Then open http://localhost:3000, upload `sample_data/sales.csv` and `sample_data/regions.csv`, and try:
- *"what is the total revenue?"* → a single computed number
- *"show the monthly revenue trend"* → a line chart
- *"revenue by region"* → then a follow-up *"now compare each region to its quarterly target"* (a cross-file join + multi-turn)

Every answer shows the pandas that produced it (click **show generated analysis**) — the system is auditable, not a black box.

---

## Libraries used, and why

| Layer | Choice | Why |
|---|---|---|
| Compute | **pandas / numpy** | The point of the design — real, deterministic computation over the data. |
| API | **FastAPI** | Typed request/response models, async file uploads, tiny surface. |
| LLM | **Anthropic (Claude)**, behind a thin client | The engine is abstracted (`llm/client.py`) so the vendor/model is swappable; Claude is the default. Structured planning + short narration. |
| Validation | **Pydantic** | One source of truth for the HTTP contract, shared conceptually with the frontend types. |
| Frontend | **Next.js + React** | Standard, fast to build a clean upload + chat UI. |
| Charts | **Recharts** | The backend emits a chart *spec*; Recharts renders it. Backend stays presentation-free. |

No vector database, by design — see the core decision.

---

## How I would evaluate this

The assignment asks how I'd validate the system; here is how I'd approach each axis.

**Accuracy of AI-generated insights.** Because the numbers are computed, "accuracy" reduces to *did the plan answer the right question* — which is evaluable. I'd build a **golden set** of questions over fixed datasets, each with a hand-written reference pandas expression, and assert the system's result matches the reference within tolerance. This isolates the only probabilistic step (planning). I'd track plan-accuracy as the headline metric, and separately measure **grounding** (does the narrated answer only cite figures present in the computed result — checkable by extracting numbers from the answer and confirming each appears in the result).

**Performance on large datasets.** Two dimensions. (a) *Compute*: benchmark end-to-end latency as row count scales (10k → 1M → 10M), and push heavy aggregations toward chunked/columnar execution (or DuckDB) behind the same executor interface. (b) *LLM cost/latency*: the planner sees only the schema, so its cost is independent of data size — and the **execution-plan cache** means recurring question shapes skip the model entirely. I'd report cache hit-rate and cost-per-query under a realistic repeated-query workload.

**Edge cases & robustness.** A test matrix over: malformed/empty CSVs; mixed or dirty types (currency strings, inconsistent dates); high-null columns; ambiguous questions ("show me the good months") → the system should ask for clarification rather than guess; questions referencing non-existent columns → graceful failure, not a crash; cross-file questions with no real join; and **adversarial input** (prompt-injection in a cell, attempts to make the planner emit unsafe code) → caught by the executor's denylist and restricted namespace. The verifier's sanity checks and the deterministic error paths mean a bad plan returns an explained failure, never a fabricated number.

---

## Security note

Executing model-generated code is a genuine risk and I've treated it as one. Generated pandas runs in a **restricted namespace** — no builtins beyond a safe set, no imports, only pandas/numpy and the dataframes — with a **static denylist** as defense-in-depth (`core/executor.py`). For production I would harden this further: a subprocess/container sandbox or `RestrictedPython`, with CPU/memory limits. The current approach is appropriate for a PoC and the boundary is explicit rather than assumed.

---

## What I deliberately scoped out

The retrieval philosophy here — *resolve by structure and intent first, treat embeddings as a bounded secondary signal, never RAG the data* — and the execution-plan cache are adapted from a larger memory system I've built (a stratified, intent-weighted retrieval engine). That full system was **the wrong tool for this scope**: a knowledge-graph or multi-layer cognitive memory over tabular data would add complexity without serving the task, because structured data is already computable. So I implemented a **right-sized** version: a semantic schema profile with a small join graph, a two-layer conversation memory, and a schema-shape + intent plan cache. Knowing what *not* to build is part of the design.

---

## License

© 2026 Mahika Jadhav. All rights reserved. This code is shared for **evaluation
purposes only** — see [`LICENSE`](./LICENSE). It may be viewed and run to assess
the author's work, but not used, copied, modified, redeployed, or offered as a
service without written permission.
