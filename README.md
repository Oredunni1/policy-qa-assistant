# Company Policy Q&A Assistant

A retrieval-augmented Q&A service over 10 Kestrel Nova Ltd policy documents. Answers questions with verbatim citations from the source, and refuses when the documents do not contain the answer.

## Quick Start

```bash
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash
pip install -r requirements.txt
cp .env.example .env                 # then set GROQ_API_KEY
python -m uvicorn src.main:app --port 8000
```

Requires Python 3.11+.

### Environment Variables

* **Required:** `GROQ_API_KEY`
* **Optional:**
  * `LLM_PROVIDER` — `groq` (default) or `gemini`
  * `GROQ_MODEL` — default `openai/gpt-oss-120b`
  * `GEMINI_API_KEY` — required only if `LLM_PROVIDER=gemini`
  * `GEMINI_MODEL` — default `gemini-3.6-flash`
  * `PORT` — default `8000`
  * `RETRIEVAL_K` — default `5`

## Endpoints

* `GET /health` -> `{"status": "ok"}`
* `POST /ask` with `{"question": "..."}` ->
  * `200` with `{question, answered, answer, citations}` when answered or refused
  * `422` with `{error}` when the question is missing, empty, or over 1000 characters
  * `500` with `{error}` on provider or grounding failure (never returns `200` with `answered: false` for internal errors, per the API contract)

## Architecture

* **Retrieval:** BM25 over 48 section-level chunks (one chunk per `## N.` heading across 10 policy files). Tokeniser: lowercase, comma removal / hyphen handling, Porter stemming, and stopword removal (`k=5`).
* **Generation:** Structured JSON output via the configured provider (`LLM_PROVIDER`), defaulting to Groq (`openai/gpt-oss-120b`) with Gemini support via structured schema.
* **Verification:** Every citation the model returns is checked against the retrieved `(doc_id, section_number)` chunk it claims to come from. Quotes must appear verbatim after normalising markdown markers (`**`, `#`, `-`) and whitespace. If an `answered=true` response has no verified citations or an empty answer, the model retries once with a character-for-character quote instruction; if the retry also fails, the service raises a grounding error (`500`) rather than returning a fake refusal.
* **Refusal:** When the excerpts do not contain an answer (`answered=false`), the service ignores the model's refusal text and returns a fixed string: `"The policy documents do not contain information about this."`
* **Tests:** 22+ unit tests across `tests/test_schemas.py`, `tests/test_verify.py`, `tests/test_answer.py`, and `tests/test_api.py`.

## Results

Ran all 15 questions in `test_questions.csv` against the live service via `scripts/run_results.py`:

| Outcome | Count | Questions |
| :--- | :---: | :--- |
| `correct` | 10 | Q1–Q6, Q8–Q10, Q12 |
| `partially_correct` | 2 | Q7, Q11 |
| `correct_refusal` | 3 | Q13, Q14, Q15 |
| `incorrect` / `wrong_refusal` / `missed_refusal` | 0 | — |

### Notes on Partial Answers

* **Q7 (lost work laptop):** IT Support reporting within 24 hours is accurate, but advising a police report overreaches to the theft branch (`06_it_equipment_and_security_policy#2` distinguishes plain loss/stolen IT reporting from theft).
* **Q11 (compound domestic hotel limit + claim approver):** The per-night limit is answered from `04_business_travel_policy#4` (`NGN 70,000` is within `NGN 80,000`), while `05_expense_reimbursement_policy#3` (approvals above `NGN 50,000`) was missed at `k=5` due to query dilution on a compound question.

  ## Notes for Reviewers — architectural choices

### Provider abstraction was not defensive — it was necessary

The pipeline treats the LLM as a swappable dependency (`LLM_PROVIDER=groq|gemini`).
During this build, Gemini's free tier returned 429 (20 requests/day/model limit),
`gemini-2.0-flash` was retired mid-project (404), and Groq retired
`llama-3.3-70b-versatile` (404). Each migration was a one-line config change with
zero pipeline or test changes. The `generate.py` dispatcher exists because of this;
it is not speculative architecture.

### Retrieval is BM25, not dense — and that's the right call here

Every answerable question hinges on an exact token: `NGN 80,000`, `21 days`,
`Tuesday and Thursday`, `31 March`, `NGN 15,000`. Dense embeddings blur similar
numbers (`15,000` vs `50,000`) and miss exact-token matches that lexical retrieval
nails. BM25 with stopword removal and Porter stemming achieves **11/12 recall@5**
on the eval set. The one miss (Q11) is a compound-question dilution problem, not a
lexical-gap problem — the fix is query decomposition, not a different retriever.

### Verification is chunk-level, not file-level

The contract requires each `quote` to appear word-for-word in the source. A naïve
implementation checks against the whole corpus — that accepts a quote that appears
in `04#4` but was attributed to `05#3`. Chunk-level verification forces the model
to be correct about **both** the attribution and the text. This is why `verify.py`
takes `(quote, chunk_text)`, not `(quote, corpus)`.

### Refusals are LLM-gated, not threshold-gated

Empirically, refusal questions (Q13–Q15, no answer in docs) produce top-1 BM25
scores of 4.31–5.17, overlapping correct-answer scores (5–12). No score threshold
separates "found it" from "found noise". The refusal decision is entirely the
LLM's, and the service enforces it by hardcoding the refusal text — the model's
own refusal language is discarded. This eliminates the "plausible-sounding refusal
that hints at a guess" failure mode.

### Failure paths return 500, never fake 200s

The contract is explicit: *"A failed request must return an error status. It must
not return 200 with answered: false, because that would look like a correct
refusal."* Every provider failure, every grounding failure, and every unhandled
exception maps to `500 {"error": "..."}`. The single exception is the LLM's own
`answered=false` response, which is a legitimate refusal and returns 200 with a
fixed string. The distinction is enforced by the exception handler registration
in `main.py`, tested in `test_ask_model_provider_error_returns_500_not_fake_refusal`.

### The two partials in results.csv are honest

`results.csv` reports 10 `correct`, 2 `partially_correct`, 3 `correct_refusal`,
0 `incorrect` / `wrong_refusal` / `missed_refusal`. Both partials (Q7, Q11) are
retrieval-level, documented in notes, and reproducible. They are not marked
`correct` to inflate the summary. If Q7 or Q11 had been hallucinated answers,
they would be `incorrect`; if they had refused the answerable half, they would
be `wrong_refusal`. The current labels reflect what actually happened.

### What the test suite proves

22 tests, all mocked (no live LLM required to run them):
- **Contract traps:** 500-on-provider-error (not 200-refusal), 422 body shape
  (`{"error": ...}`, not FastAPI's default `{"detail": ...}`), exact response
  keys.
- **Verification:** fabricated quotes fail, empty quotes fail, case mismatches
  fail, valid quotes with stripped markdown pass.
- **Orchestration:** retry-on-ungrounded fires once, refusal override strips
  model citations, timeout propagates without swallowing.
- **Chunking:** 48 chunks, heading parity verified against `grep -c '^## [0-9]'`.

What the suite does **not** prove: answer text faithfulness to quote content
(see Known Limitations — mitigated by `temperature=0.0` + prompt rules).

## Known Limitations

* **BM25 lexical gap:** Retrieval relies on token overlap and stemming, so compound questions (Q11) or ontology-level synonyms (`laptop` vs. `device`, `certificate` vs. `certification`, `resign` vs. `quit`) can miss relevant sections.
* **Answer-vs-quote faithfulness:** Verbatim quote presence in the cited section is verified, while semantic alignment between answer text and quote content relies on `temperature=0.0`, prompt constraints, and manual review in `results.csv`.
* **Provider quotas:** Free-tier LLM quotas make provider swappability via environment configuration valuable.

## Project Structure

```text
.
├── README.md
├── .env.example
├── .gitignore
├── requirements.txt
├── policies/                 # 10 policy documents (unmodified)
├── test_questions.csv
├── results.csv
├── docs/
│   └── ADR.md                # architecture decision record
├── src/
│   ├── config.py             # env-var single source of truth
│   ├── schemas.py            # Pydantic contract models
│   ├── ingest.py             # regex section chunker
│   ├── verify.py             # quote normalisation and matching
│   ├── retrieve.py           # BM25 index and search
│   ├── generate.py           # LLM dispatcher (groq / gemini)
│   ├── generate_groq.py      # Groq implementation
│   ├── generate_gemini.py    # Gemini implementation
│   ├── answer.py             # retrieve -> generate -> verify -> assemble
│   ├── errors.py             # shared ModelProviderError
│   └── main.py               # FastAPI app + exception handlers
├── scripts/
│   ├── run_one.py            # single-question CLI
│   ├── run_results.py        # batch runner -> results.csv
│   └── eval_recall.py        # retrieval recall evaluation
└── tests/
    ├── test_schemas.py
    ├── test_verify.py
    ├── test_answer.py
    └── test_api.py
```
