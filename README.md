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