"""
hallucination_eval.py
======================
Self-contained LLM-as-judge evaluation for the GENERATION layer of a RAG
pipeline. One file, no separate adapter module -- drop this next to your
main.py and run it.

WHAT IT DOES
------------
For every (question, reference_answer) pair in your dataset:
  1. Calls your RAG app to get its generated answer + the chunks it
     retrieved to produce that answer (see "RAG INTEGRATION" section below
     -- that's the only part you'd ever need to touch for a different
     project).
  2. Sends the question, the generated answer, and every retrieved chunk
     to a JUDGE LLM (a second, independent LLM call) which:
       a. Breaks the answer into atomic factual claims and checks each one
          against the chunks ONLY (not its own world knowledge) as
          SUPPORTED / CONTRADICTED / NOT_FOUND.
       b. Scores each individual chunk true/false for whether it supports
          the answer at all -- a "hallucination matrix" you can read chunk
          by chunk.
       c. Separately compares the generated answer to your reference
          answer and labels it CORRECT / PARTIALLY_CORRECT / INCORRECT.
  3. Writes one row per question to a CSV with the hallucination rate,
     verdict, chunk-level matrix, and claim-level detail.

DATASET FORMAT (yours -- question + reference answer only)
------------------------------------------------------------
JSON, a list of objects (default expected format):
    [
      {"id": 1, "question": "What is the management fee for Fund X?", "reference_answer": "1.5% per annum"},
      {"id": 2, "question": "...", "reference_answer": "..."}
    ]
"id" is optional (auto-numbered if missing).

CSV with columns question,reference_answer is also accepted -- the script
picks the loader based on the file extension (.json vs .csv).

USAGE
-----
    python hallucination_eval.py
    python hallucination_eval.py --dataset dataset.json --output eval_results.csv
    python hallucination_eval.py --limit 5          # quick smoke test
    python hallucination_eval.py --sleep 1.0         # gentler on rate limits
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


# ============================================================
# 1. CONFIG
# ============================================================

DEFAULT_DATASET_PATH = "evaluation_dataset.json"
DEFAULT_OUTPUT_PATH = "hallucination_eval_results.csv"

# Judge model: deliberately configurable separately from whatever model
# your RAG app uses internally, so you can point it at a stronger / more
# independent model and avoid a model grading its own homework.
DEFAULT_JUDGE_MODEL = os.environ.get("JUDGE_MODEL_NAME", "openai/gpt-oss-120b")

JUDGE_CALL_DELAY_SECONDS = 0.0  # override with --sleep if you hit rate limits

# Cap how much raw chunk text lands in a CSV cell so the file stays
# readable; the judge still sees the full, untruncated chunk text.
MAX_CHUNK_PREVIEW_CHARS = 4000


# ============================================================
# 2. RAG INTEGRATION  -- edit this block only, for a different project
# ============================================================
# Everything below this point in the file is generic. This block is the
# ONLY place that knows about your specific RAG app. It is embedded
# directly in this script (no separate adapter file) per your request --
# if you point this at a different project, just rewrite the inside of
# get_answer_and_chunks().

MAIN_PY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MAIN_PY_DIR))

import main as rag_app  # noqa: E402  -- your project's main.py, imported once

# This must match the separator main.py's build_context() uses to join
# chunks together inside the single context string it returns.
RAG_CHUNK_SEPARATOR = "\n\n==============================\n\n"
RAG_TRUNCATION_MARKER = "\n\n[Context truncated]"


def get_answer_and_chunks(question: str):
    """
    Calls YOUR RAG app for one question and returns (answer, chunks) where
    chunks is a list of individual retrieved-chunk strings.

    Currently wired to: main.answer_query_with_context(question)
    -> (answer: str, context: str)   [context = all chunks joined together]

    so we split `context` back apart on RAG_CHUNK_SEPARATOR. If your
    project's function already returns a list of chunks (instead of one
    joined string), skip the splitting and just return it directly --
    the rest of this script only cares that you hand back
    (answer: str, chunks: list[str]).
    """
    answer, context = rag_app.answer_query_with_context(question)

    if not context:
        return answer, []

    if context.endswith(RAG_TRUNCATION_MARKER):
        context = context[: -len(RAG_TRUNCATION_MARKER)]

    chunks = [part.strip() for part in context.split(RAG_CHUNK_SEPARATOR) if part.strip()]
    return answer, chunks


# ============================================================
# 3. DATASET LOADING (question + reference_answer only)
# ============================================================

def load_dataset(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            items = json.load(f)
    elif path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as f:
            items = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported dataset extension '{path.suffix}' (use .csv or .json)")

    if not items:
        raise ValueError(f"Dataset '{path}' is empty.")
    if "question" not in items[0]:
        raise ValueError(
            f"Dataset '{path}' rows must have a 'question' field "
            f"(found: {list(items[0].keys())})."
        )

    normalized = []
    for i, item in enumerate(items, start=1):
        normalized.append({
            "id": item.get("id") or item.get("question_id") or i,
            "question": (item.get("question") or "").strip(),
            "reference_answer": (item.get("reference_answer") or "").strip(),
        })
    return [item for item in normalized if item["question"]]


# ============================================================
# 4. JUDGE LLM
# ============================================================

def get_judge_llm(model_name=DEFAULT_JUDGE_MODEL):
    from langchain_groq import ChatGroq

    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY not set. Put it in your .env file."
        )

    return ChatGroq(
        model=model_name,
        temperature=0,
        groq_api_key=api_key,
        max_tokens=2000,
    )


JUDGE_INSTRUCTIONS = """You are a strict, impartial fact-checking judge for a \
Retrieval-Augmented Generation (RAG) system. You will be shown a QUESTION, \
the RAG system's ANSWER, the numbered CONTEXT CHUNKS retrieved to produce \
it, and (optionally) a REFERENCE ANSWER.

PART A -- FAITHFULNESS / HALLUCINATION CHECK (judge the answer ONLY \
against the chunks; ignore your own outside knowledge -- a true-in-reality \
fact that isn't in any chunk still counts as NOT_FOUND, because the RAG \
system had no basis for saying it):

Step 1: If the ANSWER is an abstention (says the info could not be found / \
isn't available, with no factual claims of its own), set "is_abstention": \
true, "claims": [], and "chunk_support" as an array of `false` of length \
equal to the number of chunks shown.

Step 2: Otherwise, break the ANSWER into a small number of atomic factual \
claims (one discrete fact each -- a figure, a date, a name, a relationship). \
For each claim decide:
  SUPPORTED    - a chunk explicitly backs this claim (give its number)
  CONTRADICTED - a chunk states something that conflicts with this claim
  NOT_FOUND    - no chunk says anything about this claim either way

Step 3: ALSO score each chunk independently: does this chunk, on its own, \
support at least part of the answer? Return one boolean per chunk, in the \
same order as shown, in "chunk_support".

PART B -- CORRECTNESS VS REFERENCE (only meaningful if a REFERENCE ANSWER \
is given below; if none is given, use verdict "NOT_ENOUGH_INFO"):
Compare the ANSWER to the REFERENCE ANSWER: CORRECT, PARTIALLY_CORRECT, or \
INCORRECT.

Respond with ONLY valid JSON, no markdown fences, no commentary, matching \
exactly:

{
  "is_abstention": <true|false>,
  "claims": [
    {"claim": "<short text>", "verdict": "SUPPORTED|CONTRADICTED|NOT_FOUND", "supporting_chunk": <int or null>, "explanation": "<one sentence>"}
  ],
  "chunk_support": [<true|false>, ...],
  "correctness_vs_reference": {"verdict": "CORRECT|PARTIALLY_CORRECT|INCORRECT|NOT_ENOUGH_INFO", "explanation": "<one sentence>"}
}
"""


def build_judge_prompt(question, answer, chunks, reference_answer):
    chunks_block = "\n\n".join(
        f"[CHUNK {i + 1}]\n{c}" for i, c in enumerate(chunks)
    ) or "(No chunks were retrieved.)"

    reference_block = reference_answer.strip() if reference_answer.strip() else "(none provided)"

    return f"""{JUDGE_INSTRUCTIONS}

QUESTION:
{question}

ANSWER:
{answer}

CONTEXT CHUNKS (k={len(chunks)}):
{chunks_block}

REFERENCE ANSWER:
{reference_block}

JSON:"""


def _extract_json(raw_text: str) -> dict:
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    return json.loads(text)


def _call_judge(judge_llm, prompt, max_retries=3):
    last_err = None
    for attempt in range(max_retries):
        try:
            response = judge_llm.invoke(prompt)
            return getattr(response, "content", str(response))
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Judge LLM call failed after {max_retries} retries: {last_err}")


# ============================================================
# 5. SCORING
# ============================================================

def _hallucination_verdict(rate):
    if rate is None:
        return "ABSTAINED"
    if rate == 0:
        return "GROUNDED"
    if rate < 25:
        return "MOSTLY_GROUNDED"
    if rate < 70:
        return "PARTIALLY_HALLUCINATED"
    return "HALLUCINATED"


def judge_answer(judge_llm, question, answer, chunks, reference_answer):
    """Runs the judge on one question and returns a flat metrics dict."""
    prompt = build_judge_prompt(question, answer, chunks, reference_answer)

    parsed, raw_text, parse_error = None, "", ""
    for _ in range(2):
        raw_text = _call_judge(judge_llm, prompt)
        try:
            parsed = _extract_json(raw_text)
            break
        except Exception as e:  # noqa: BLE001
            parse_error = str(e)
            continue

    if parsed is None:
        return {
            "k_chunks_retrieved": len(chunks),
            "chunk_support_matrix": "",
            "chunk_support_rate_pct": "",
            "total_claims": "", "supported_claims": "", "contradicted_claims": "",
            "not_found_claims": "", "hallucination_rate_pct": "",
            "hallucination_verdict": "JUDGE_PARSE_ERROR",
            "correctness_vs_reference": "", "correctness_explanation": "",
            "claim_details": "",
            "error": f"Failed to parse judge JSON: {parse_error}. Raw: {raw_text[:300]}",
        }

    is_abstention = bool(parsed.get("is_abstention", False))
    claims = parsed.get("claims", []) or []
    chunk_support = parsed.get("chunk_support", []) or []

    total = len(claims)
    supported = sum(1 for c in claims if c.get("verdict") == "SUPPORTED")
    contradicted = sum(1 for c in claims if c.get("verdict") == "CONTRADICTED")
    not_found = sum(1 for c in claims if c.get("verdict") == "NOT_FOUND")

    if is_abstention:
        hallucination_rate = None
    elif total == 0:
        hallucination_rate = 0.0
    else:
        hallucination_rate = round((contradicted + not_found) / total * 100, 1)

    if chunk_support and len(chunk_support) == len(chunks):
        chunk_support_matrix = ",".join("1" if v else "0" for v in chunk_support)
        chunk_support_rate = round(100 * sum(1 for v in chunk_support if v) / len(chunks), 1)
    else:
        chunk_support_matrix = ""
        chunk_support_rate = ""

    correctness = parsed.get("correctness_vs_reference", {}) or {}

    return {
        "k_chunks_retrieved": len(chunks),
        "chunk_support_matrix": chunk_support_matrix,
        "chunk_support_rate_pct": chunk_support_rate,
        "total_claims": total,
        "supported_claims": supported,
        "contradicted_claims": contradicted,
        "not_found_claims": not_found,
        "hallucination_rate_pct": "" if hallucination_rate is None else hallucination_rate,
        "hallucination_verdict": _hallucination_verdict(hallucination_rate),
        "correctness_vs_reference": correctness.get("verdict", ""),
        "correctness_explanation": correctness.get("explanation", ""),
        "claim_details": json.dumps(claims, ensure_ascii=False),
        "error": "",
    }


# ============================================================
# 6. CSV OUTPUT
# ============================================================

CSV_COLUMNS = [
    "id",
    "question",
    "reference_answer",
    "generated_answer",
    "k_chunks_retrieved",
    "hallucination_rate_pct",
    "hallucination_verdict",
    "chunk_support_matrix",
    "chunk_support_rate_pct",
    "total_claims",
    "supported_claims",
    "contradicted_claims",
    "not_found_claims",
    "correctness_vs_reference",
    "correctness_explanation",
    "retrieved_chunks",
    "claim_details",
    "error",
]


def _preview_chunks(chunks):
    joined = "\n\n---\n\n".join(chunks)
    if len(joined) > MAX_CHUNK_PREVIEW_CHARS:
        joined = joined[:MAX_CHUNK_PREVIEW_CHARS] + "\n\n[...truncated for CSV...]"
    return joined


def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults -> {path}")


def print_summary(rows):
    rates = [r["hallucination_rate_pct"] for r in rows if isinstance(r["hallucination_rate_pct"], (int, float))]
    n_total = len(rows)
    n_hallucinated = sum(1 for r in rows if r["hallucination_verdict"] == "HALLUCINATED")
    n_partial = sum(1 for r in rows if r["hallucination_verdict"] == "PARTIALLY_HALLUCINATED")
    n_grounded = sum(1 for r in rows if r["hallucination_verdict"] in ("GROUNDED", "MOSTLY_GROUNDED"))
    n_abstained = sum(1 for r in rows if r["hallucination_verdict"] == "ABSTAINED")
    n_errors = sum(1 for r in rows if r["error"])

    print("\n" + "=" * 60)
    print("HALLUCINATION EVAL SUMMARY")
    print("=" * 60)
    print(f"Total questions:            {n_total}")
    print(f"Grounded / mostly grounded: {n_grounded}")
    print(f"Partially hallucinated:     {n_partial}")
    print(f"Hallucinated:               {n_hallucinated}")
    print(f"Abstained (no answer):      {n_abstained}")
    print(f"Errors:                     {n_errors}")
    if rates:
        print(f"Avg hallucination rate:     {sum(rates) / len(rates):.1f}%")
        print(f"Max hallucination rate:     {max(rates):.1f}%")
    print("=" * 60)


# ============================================================
# 7. MAIN
# ============================================================

def evaluate_item(item, judge_llm, sleep_seconds):
    question = item["question"]
    reference_answer = item["reference_answer"]

    print(f"\n--- [{item['id']}] {question}")

    try:
        answer, chunks = get_answer_and_chunks(question)
    except Exception as e:  # noqa: BLE001
        print(f"  [generation error] {e}")
        row = {col: "" for col in CSV_COLUMNS}
        row.update({
            "id": item["id"], "question": question, "reference_answer": reference_answer,
            "generated_answer": "", "hallucination_verdict": "RAG_ERROR",
            "error": f"RAG call raised: {e}",
        })
        return row

    print(f"  Answer: {answer[:200]}")
    print(f"  Chunks retrieved (k): {len(chunks)}")

    if sleep_seconds:
        time.sleep(sleep_seconds)

    metrics = judge_answer(judge_llm, question, answer, chunks, reference_answer)

    row = {
        "id": item["id"],
        "question": question,
        "reference_answer": reference_answer,
        "generated_answer": answer,
        "retrieved_chunks": _preview_chunks(chunks),
        **metrics,
    }
    return row


def main():
    parser = argparse.ArgumentParser(
        description="Self-contained LLM-as-judge hallucination eval for a RAG generation layer."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET_PATH,
                         help="CSV or JSON with 'question' and 'reference_answer' fields.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N questions.")
    parser.add_argument("--sleep", type=float, default=JUDGE_CALL_DELAY_SECONDS,
                         help="Seconds to sleep before each judge call (rate-limit friendly).")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = MAIN_PY_DIR / dataset_path

    print(f"Loading dataset: {dataset_path}")
    items = load_dataset(dataset_path)
    if args.limit:
        items = items[: args.limit]
    print(f"Loaded {len(items)} question(s).")

    print(f"Initializing judge LLM ({args.judge_model})...")
    judge_llm = get_judge_llm(args.judge_model)

    rows = [evaluate_item(item, judge_llm, args.sleep) for item in items]

    print_summary(rows)
    save_csv(rows, args.output)


if __name__ == "__main__":
    main()