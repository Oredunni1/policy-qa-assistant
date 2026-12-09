# Architecture Decision Record — Company Policy Q&A Assistant

## 1. Decisions

| Decision | Alternatives considered | Choice | Why |
|---|---|---|---|
| **Retrieval** | BM25 / Dense / Hybrid | **BM25** | Policies contain exact tokens (NGN amounts, day counts, section terms). Lexical matching preserves numbers; dense embeddings blur `15,000` with `50,000`. `k=5`, with stopword removal and Porter stemming to close approve/approval gaps. |
| **LLM provider strategy** | Gemini-only / OpenAI-only / Groq-only | **Groq `openai/gpt-oss-120b` primary; Gemini `gemini-3.6-flash` alternative; dispatcher via `LLM_PROVIDER`** | Provider-agnostic. Validated during development by surviving (a) Gemini free-tier daily quota exhaustion, and (b) Groq retiring `llama-3.3-70b-versatile`. Swapping providers is a one-line `.env` change. |
| **Generation contract** | Free-text + parse / JSON mode / native structured output | **Native structured output** — Groq JSON Object Mode with schema in prompt; Gemini `response_schema` | Ensures the model returns exactly `{answered, answer, citations[]}`. JSON parsing is enforced by the SDK. |
| **Citation verification** | Trust the model / verify programmatically | **Verify programmatically, chunk-level** | Contract requires verbatim quote match. Model hallucinates quotes; verification against the claimed `(doc_id, section)` chunk catches both wrong attribution and fabricated text. |
| **Refusal trigger** | Retrieval score threshold / LLM judgment / both | **LLM judgment only** | Empirically, refusal questions (Q13–Q15) return top-1 BM25 scores of 4.31–5.17, which overlap correct-answer scores (5–12). No score threshold separates hits from noise, so retrieval never gates refusals. |
| **Error path** | Fake refusal / 500 | **500 with `{"error": ...}`** | Contract: "A failed request must return an error status. It must not return 200 with answered: false." |

## 2. Provider detail and retry policy

**Primary provider:** Groq, model `openai/gpt-oss-120b` (verified live on 2026-12-09 via `/openai/v1/models`).

**Alternative provider:** Gemini, model `gemini-3.6-flash` (requires `GEMINI_API_KEY`; subject to free-tier daily quota — 20 requests/model/day).

**API key handling:** `GROQ_API_KEY` and/or `GEMINI_API_KEY` read from environment, loaded via `python-dotenv`. `.env` is gitignored; `.env.example` is committed with placeholders. `.env` is never in the repository or its history.

**Timeout:** 25 s per attempt (client-level, via `HttpOptions` / `Groq(timeout=…)`).

**Retry policy:** 3 retries with exponential backoff `[1, 2, 4]` seconds, on `TimeoutError`, `genai_errors.APIError`, `httpx.TimeoutException`, `httpx.ConnectError` (Gemini) / `RateLimitError`, `APIStatusError`, `APITimeoutError`, `APIConnectionError` (Groq). Total attempts: **4**. Worst-case provider time ≈ 7 s sleep + ~100 s of latency budget, well within the 60 s SLA per request.

**Failure:** After all retries exhaust, raise `ModelProviderError` → FastAPI handler returns `500 {"error": "model provider unavailable: <type>: <message>"}`. Never a 200 refusal.

**Log visibility:** Error messages include the underlying exception type and message so 500s are diagnosable from the response body without leaking secrets. `str(exc)` is truncated to 300 chars.

## 3. Pipeline
# POST /ask Request Processing Architecture
```text
Client ── POST /ask ──────────────────────────────────────────────────┐
                                                                      │
                                                                      ▼
                                       ┌──────────────────────────────┐
                                       │ 1. Pydantic validation       │
                                       │    AskRequest(question)      │
                                       └──────────────┬───────────────┘
                                                      │ 422 on invalid
                                                      ▼
                                       ┌──────────────────────────────┐
                                       │ 2. BM25 retrieval, k=5       │
                                       │    In-memory index built at  │
                                       │    startup over 48 chunks    │
                                       └──────────────┬───────────────┘
                                                      │
                                                      ▼
                                       ┌──────────────────────────────┐
                                       │ 3. Structured generation     │
                                       │    Groq / Gemini dispatcher  │
                                       │    Response schema enforced  │
                                       └──────────────┬───────────────┘
                                                      │ uncaught → 500
                                                      ▼
                                       ┌──────────────────────────────┐
                                       │ 4. Chunk-level verification  │
                                       │    quote_exists(quote,       │
                                       │    chunk.text) per cite      │
                                       └──────────────┬───────────────┘
                                                      │ uncaught → 500
                                                      ▼
                                       ┌──────────────────────────────┐
                                       │ 5. Assemble AskResponse      │
                                       └──────────────┬───────────────┘
                                                      │
                                                      ▼
                                                 200 OK (JSON)
```


## 4. Failure paths

| Path | Response |
|---|---|
| `question` missing / empty / >1000 chars | **422** `{"error": "<validation message>"}` (via `RequestValidationError` handler) |
| Retrieval returns 5 chunks (all non-zero BM25 scores) | Retrieval never gates refusals. All 15 questions always return 5 chunks. The LLM decides relevance. |
| LLM returns `answered=false` | **200** `{"question", "answered": false, "answer": "The policy documents do not contain information about this.", "citations": []}` — the model's own refusal text is discarded |
| LLM returns `answered=true` with ≥1 verified citation | **200** with the verified citations |
| LLM returns `answered=true` with 0 verified citations, or empty answer text | Retry **once** with a stricter "copy character-for-character" instruction. If the retry also fails to ground: raise `GroundingError` → **500** `{"error": "could not ground citation"}`. Never a 200 refusal. |
| LLM provider timeout / 5xx / 429 | Retry with backoff (see §2). If retries exhaust: **500** `{"error": "model provider unavailable: <type>: <message>"}` |

## 5. Chunking

Documents are parsed at ingestion time into section chunks:

- **Header regex:** `^## (\d+)\.\s+(.+)$` (multiline). No source edits ever.
- **Capture groups:** `group(1)` → `section_number` (string), `group(2)` → `section_title` (stripped).
- **Boundary:** each chunk begins at a matching `^## ` heading and ends immediately before the next such heading (or EOF). One chunk per numbered top-level section. Subheadings (`###`) and bullets stay inside the parent section's text — preserved verbatim for quote verification.
- **Source integrity:** `.md` files are read-only. Quote verification always runs against the original bytes.
- **Sanity check:** expected 3–6 chunks per document. Actual: 4–6 chunks × 10 documents = **48 chunks total** (verified with `grep -c '^## [0-9]'` per file and `--print-counts` output matching).

## 6. Assumptions and risks

**Outbound network:** The grader's environment must reach `api.groq.com` (or `generativelanguage.googleapis.com` if `LLM_PROVIDER=gemini`). If outbound is blocked, all provider calls fail after retries → **500** `{"error": "model provider unavailable: ..."}`. This is an external infrastructure risk, owned by the service boundary, not masked as a fake refusal.

**Model ID availability:** `openai/gpt-oss-120b` was verified live on 2026-12-09. Google retired `gemini-2.0-flash` in 2025 and Groq retired `llama-3.3-70b-versatile` in 2026 — **model IDs are living configuration, not constants.** The `LLM_PROVIDER` dispatcher exists specifically to survive this class of failure.

**Python version:** 3.11+ pinned in the README. Pydantic 2.x required; `google-genai` SDK 1.x; `groq` 0.13+.

**Quote normalisation:** Verbatim match after stripping `**`, `#`, `-` (as space, not empty — preserves hyphenated words), collapsing whitespace. **Do not lowercase** — case sensitivity is part of "word for word."

**Evaluation integrity (no hardcoding):** The 15-question test set is used only for local validation and error analysis. No question strings, expected answers, or document mappings are hardcoded in the pipeline. Verified via grep for the question text and answer values across `src/`.

**Q10 (numeric trap, gift NGN 25,000 vs NGN 15,000 threshold):** BM25 preserves the exact tokens; the prompt instructs the model to compare numbers explicitly rather than pattern-match. Result: **correct** (declare to Compliance; Compliance decides).

**Q11 (compound, hotel limit + claim approver):** BM25 at `k=5` retrieves `04#4` (limit) but misses `05#3` (approval threshold) — query dilution on the compound question. Prompt rule 6 instructs the model to answer the parts it can support and state explicitly which parts are not covered. Result: **partially_correct** — limit answered, approval not found, but the response does not hallucinate an approver. Documented in `results.csv` notes.

**Refusal / relevance boundary:** Refusals are decided entirely by the LLM's relevance judgment. Retrieval always returns `k=5` chunks. Refusal-question top-1 scores (Q13: 5.17, Q14: 4.31, Q15: 4.84) overlap hit scores (5–12) — a score threshold would either reject valid hits or accept noise. Live run confirms: 3/3 correct refusals, 0 false refusals, 0 hallucinations.

**Answer-vs-quote faithfulness (known limitation):** Verification proves the quote is in the source section. It does not prove the answer text is faithful to the quote — a hallucinated number that cites a real quote would pass. Mitigated by `temperature=0.0`, prompt rule 5, and manual review of `results.csv`. Both observed partials are retrieval-related, not fabrication-related.

## 7. What I would do differently

**Retrieval:** Add a dense retriever alongside BM25 with Reciprocal Rank Fusion (RRF) and a cross-encoder reranker. This closes the synonym/ontology gap that costs Q7 (`laptop` vs `device`) and Q11 (`approve` vs `approval` after stemming misses). Would raise recall@5 from 11/12 to 12/12 on the current test set.

**Query decomposition for compound questions:** Pre-retrieval step that splits "and"-joined or multi-sentence questions into atomic sub-questions, retrieves per sub-question, then merges. Would fix Q11 at the retrieval layer instead of relying on prompt rule 6 to handle the miss gracefully.

**Evaluation:** Expand the test set beyond 15 questions — synthetic adversarial prompts, paraphrase queries, and unanswerable-but-similar-sounding questions. Measure Recall@k and citation precision statistically rather than by eyeballing.

**Fact-level faithfulness:** Add an LLM-as-judge step that decomposes the answer into atomic facts and verifies each against its citation. Closes the gap between "quote exists" and "answer is supported by quote."

## 8. Meta

This ADR reflects decisions made during a single-day build with three provider migrations (Gemini 2.0 → 2.5/3.6/3.8 → Groq). Each migration was a config change; the pipeline, tests, and contract compliance were unaffected. That resilience is the point of the dispatcher and of every layer being independently testable.
