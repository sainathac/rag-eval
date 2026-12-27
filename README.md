# rag-eval — learning LangSmith evaluation

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![LangSmith](https://img.shields.io/badge/LangSmith-3178C5)
![openevals](https://img.shields.io/badge/openevals-4C51BF)
![tests](https://img.shields.io/badge/tests-17%20passed-brightgreen?logo=pytest&logoColor=white)
![judge](https://img.shields.io/badge/qwen3%3A4b%20judge-7C3AED)

A hands-on learning project that evaluates the RAG chatbot next door
(`../rag-based-ai-chatbot`) with **LangChain + LangSmith**. The goal is not just
scores — it's understanding *what* the metrics mean, *why* each evaluator
exists, and *how* LangSmith's dataset → experiment → evaluator loop works.

## The learning path (in order)

| Stage | What we do | What you learn |
|---|---|---|
| 1. Setup | LangSmith account + API key in `.env` | workspace, tracing, the `langsmith` CLI |
| 2. Inspect | Run the chatbot on a few questions, read the traces | the exact input/output/retrieved shape — datasets and evaluators are built from this, never guessed |
| 3. Dataset | Write example questions with **assertion-based references** | what a "correct answer" is expressed as checkable claims, not one golden string |
| 4. Target | A function that runs the chatbot on one example's inputs | the contract between your app and `evaluate()` |
| 5. Evaluators | Code checks first, LLM judge only where needed | every metric below, and when a free deterministic check beats a judge |
| 6. Experiment | `Client().evaluate(...)` over the dataset | experiments, comparisons, feedback keys, metadata |
| 7. Diagnose | Read the failures example-by-example | retrieval miss vs generation miss vs bad reference vs bad evaluator |

## Metrics glossary (the core of the curriculum)

**Retrieval quality** — *did we fetch the right chunks?* (measured on the
context, before any answer exists)

- **Context precision** — of the chunks we retrieved, how many are relevant (noise penalty)
- **Context recall** — of the chunks that *should* have been retrieved, how many were (coverage)
- **Hit rate / MRR** — did *any* top-k chunk contain the answer? how high up was the first one?

**Generation quality** — *is the answer good, given the question and context?*

- **Groundedness / faithfulness** — is every claim in the answer supported by the retrieved context? (the anti-hallucination metric — our "No matching results found" guard is a crude version of this)
- **Answer relevance** — does the answer address the question asked?
- **Correctness** — does it match the reference answer / assertions?

**Application behavior** — *did the right pipeline even run?*

- **Intent accuracy** — did the LangGraph router send `hi` to GREETING and a real question to DOCUMENT? (100% code-checkable, no judge needed)
- **No-match behavior** — do off-corpus questions hit the filter instead of hallucinating?

**How each gets scored** (the skill's prime directive):

- **Code evaluator** — anything a machine can decide: exact phrases, required/forbidden patterns, field values, intent labels, URL presence. Free, repeatable, never disagrees with itself. *Default whenever the check is objective.*
- **LLM judge** — subjective claims only: groundedness, relevance, tone. One call per assertion, structured output with reasoning.
- **Assertions** — the dataset stores claims like `must_cite_source` / `must_not_fabricate` instead of a single golden answer, so one bad rewording doesn't fail a correct answer, and a failure names the exact criterion that broke.

## Relationship to the chatbot

The target function will talk to `../rag-based-ai-chatbot` (either importing its
graph directly or calling `localhost:8000/api/ask` — decided at Stage 4; HTTP
traces the real deployed path, imports are simpler to debug).

## Status

- [x] Stage 1a — prerequisites installed (`langsmith` SDK + CLI, `openevals`)
- [x] Stage 1b — Azure endpoint + key + agent addressing configured; probe traces
      accepted (HTTP 202) into session **`rageval-local`**
- [x] Stage 2 — real chatbot path traced into `rageval-local`; root runs inspected
      in the UI (this instance's run-query API is disabled: `/runs/query` → 501)
- [x] Stage 3 — dataset `rag-chatbot-regression` (20 examples, assertion-based)
- [x] Stage 4 — target function (`make_target(k)` over the real graph)
- [x] Stage 5 — code-only assertion evaluator (`assertion_grader`, multi-result shape)
- [x] Stage 6 — Experiment #1: k5 vs k8 → 18/20 → 19/20 all-pass; arrival
      retrieved+described at k8; one classifier non-determinism flip (swallow)
- [x] Stage 7 — diagnosis: k8 wins on retrieval metrics; −1s are router noise
      (k has no path to the classifier), dataset rubric + repetitions = next
- [x] Adopted then **reverted: `TOP_K = 8` → back to `5`** — k8 recovered the
      arrival/time-curse details but did not raise judge-grounded correctness
      (its Q11 FAILed the judge on an overclaim), while costing ~60% more
      generation-prompt tokens per DOCUMENT call; honest-incomplete answers
      preferred per judge alignment. Known cost: arrival/time-curse assertions
      will fail at k5 in future runs — accepted trade-off
- [x] Rubric fix: swallow + AWS → `must_handle_off_corpus` (both routings valid)
- [x] Experiment #2 — LLM-as-judge: `qwen3:4b` groundedness on 10 DOCUMENT
      examples → 9/10 PASS; skip-path clean; ~2 min/call (thinking model)
- [x] Judge alignment #1 — Q11 FAIL disputed by code checks, human sided with
      the judge ("directed to the Hatter" overclaims the Cat's words; the book
      never narrates a meeting). Judge 1/1 vs human labels; Q11 outputs +
      verdict = first labeled example for future prompt-change rechecks
- [x] Dimensions #1–#4 all built and smoke-validated (`context_precision`,
      `must_be_grounded`, `must_address_question`, `assertion_grader`); full
      suite runs attempted twice and killed (sleep-hang, then gateway latency
      ~4–7 min/example) — #2/#4 have completed runs, #1/#3 await one clean pass
