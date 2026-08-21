import os
import re
import json
import csv

import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings


# ============================================================
# CONFIG
# ============================================================

EMBEDDING_MODELS = {
    "model_1": "sentence-transformers/all-MiniLM-L6-v2",
    "model_2": "BAAI/bge-small-en-v1.5",
}

FROZEN_CHUNKS_PATH = "documents/frozen_chunks.json"
OUTPUT_CSV_PATH = "documents/embedding_model_comparison.csv"

TOP_K = 5


# ============================================================
# FUND DETECTION -- main.py se HOOBAHU copy kiya gaya (taake
# comparison bilkul wahi filtering use kare jo production
# pipeline use karta hai)
# ============================================================

FUND_NAMES = [
    "alfalah islamic money market fund",
    "alfalah islamic amdani fund",
    "alfalah islamic sovereign",
    "alfalah ghp islamic income fund",
    "alfalah ghp islamic income growth fund",
    "alfalah islamic income growth fund",
    "alfalah ghp islamic stock fund",
    "alfalah ghp islamic dedicated equity fund",
    "alfalah ghp islamic value fund",
    "alfalah ghp islamic prosperity planning fund",
    "alfalah ghp islamic prosperity planning fund 2",
    "alfalah islamic stable return fund",
    "alfalah balochistan islamic pension fund",
    "alfalah gopb islamic pension fund",
    "alfalah ghp islamic pension fund",
    "alfalah islamic asset allocation fund plan 1",
    "alfalah islamic asset allocation fund plan i",
    "alfalah islamic kpk employee pension fund",
    "alfalah ghp islamic kpk employee pension fund",
]

FUND_ALIASES = {
    "alfalah islamic income growth fund": "alfalah ghp islamic income growth fund",
    "income growth fund": "alfalah ghp islamic income growth fund",
    "asset allocation fund plan i": "alfalah islamic asset allocation fund plan 1",
    "asset allocation plan 1": "alfalah islamic asset allocation fund plan 1",
    "kpk employee pension fund": "alfalah islamic kpk employee pension fund",
    "alfalah ghp islamic kpk employee pension fund": "alfalah islamic kpk employee pension fund",
    "aimmf": "alfalah islamic money market fund",
    "money market fund": "alfalah islamic money market fund",
    "alfalah money market": "alfalah islamic money market fund",
    "aiaf": "alfalah islamic amdani fund",
    "amdani fund": "alfalah islamic amdani fund",
    "alfalah amdani fund": "alfalah islamic amdani fund",
    "alfalah islamic sovereign": "alfalah islamic sovereign",
    "sovereign fund": "alfalah islamic sovereign",
    "aief": "alfalah ghp islamic income fund",
}


def normalize_text(text):
    if not text:
        return ""
    text = str(text).lower()
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def detect_all_funds(query):
    query = normalize_text(query)
    detected = []

    sorted_funds = sorted(FUND_NAMES, key=len, reverse=True)
    for fund in sorted_funds:
        if fund in query and fund not in detected:
            detected.append(fund)

    for alias, canonical in FUND_ALIASES.items():
        if alias in query and canonical not in detected:
            detected.append(canonical)

    return detected


def detect_fund(query):
    funds = detect_all_funds(query)
    if funds:
        return funds[0]

    q = normalize_text(query)

    if "money market" in q and "alfalah islamic" in q:
        return "alfalah islamic money market fund"
    if "amdani" in q and "alfalah islamic" in q:
        return "alfalah islamic amdani fund"
    if "sovereign" in q and "alfalah islamic" in q:
        return "alfalah islamic sovereign"

    return None


def text_contains_fund(text, fund):
    text = normalize_text(text)
    fund = normalize_text(fund)

    if fund in text:
        return True

    fund_without_ghp = fund.replace("ghp ", "")
    text_without_ghp = text.replace("ghp ", "")
    if fund_without_ghp in text_without_ghp:
        return True

    if fund.replace("plan 1", "plan i") in text:
        return True
    if fund.replace("plan i", "plan 1") in text:
        return True

    if fund == "alfalah islamic money market fund":
        if "alfalah islamic" in text and "money market fund" in text:
            return True

    if fund == "alfalah islamic amdani fund":
        if "alfalah islamic amdani fund" in text or "islamic amdani fund" in text:
            return True

    if fund == "alfalah islamic sovereign":
        if "alfalah islamic sovereign" in text:
            return True

    if "prosperity planning fund" in fund:
        def _is_second_plan(s):
            s_compact = s.replace(" ", "").replace("-", "")
            return (
                "ktrade" in s_compact
                or "k trade" in s
                or re.search(r"\bii\b", s) is not None
                or s.strip().endswith("2")
                or " 2 " in f" {s} "
            )
        if "prosperity planning fund" in text:
            if _is_second_plan(fund) == _is_second_plan(text):
                return True

    return False



def _wrap(value):
    if value is None:
        return None
    if isinstance(value, list):
        return value
    return [value]


_RAW_TEST_SET = [
    {"question": "What is the minimum initial investment for Alfalah Islamic Money Market Fund?", "expected_chunk_id": 6},
    {"question": "What is the minimum subsequent investment for Alfalah Islamic Money Market Fund?", "expected_chunk_id": 7},
    {"question": "What is the management fee of Alfalah Islamic Money Market Fund?", "expected_chunk_id": 6},
    {"question": "What is the risk profile of Alfalah Islamic Money Market Fund?", "expected_chunk_id": 6},
    {"question": "What is the launch date of Alfalah Islamic Money Market Fund?", "expected_chunk_id": 6},
    {"question": "What is the investment objective of Alfalah Islamic Money Market Fund?", "expected_chunk_id": 11},
    {"question": "What is the sales load of Alfalah Islamic Money Market Fund?", "expected_chunk_id": 6},

    {"question": "What is the minimum initial investment for Alfalah Islamic Amdani Fund?", "expected_chunk_id": 16},
    {"question": "What is the minimum subsequent investment for Alfalah Islamic Amdani Fund?", "expected_chunk_id": 16},
    {"question": "What is the management fee of Alfalah Islamic Amdani Fund?", "expected_chunk_id": 16},
    {"question": "What is the risk profile of Alfalah Islamic Amdani Fund?", "expected_chunk_id": 16},
    {"question": "What is the launch date of Alfalah Islamic Amdani Fund?", "expected_chunk_id": 16},
    {"question": "What is the investment objective of Alfalah Islamic Amdani Fund?", "expected_chunk_id": 21},

    {"question": "What is the risk profile of Alfalah Islamic Sovereign fund?", "expected_chunk_id": 73},
    {"question": "What is the launch date of Alfalah Islamic Sovereign fund?", "expected_chunk_id": 73},

    {"question": "What is the management fee of Alfalah GHP Islamic Income Fund?", "expected_chunk_id": 26},
    {"question": "What is the risk profile of Alfalah GHP Islamic Income Fund?", "expected_chunk_id": 26},
    {"question": "What is the launch date of Alfalah GHP Islamic Income Growth Fund?", "expected_chunk_id": 36},
    {"question": "What is the risk profile of Alfalah GHP Islamic Income Growth Fund?", "expected_chunk_id": 36},
    {"question": "What is the risk profile of Alfalah GHP Islamic Stock Fund?", "expected_chunk_id": 46},
    {"question": "What is the management fee of Alfalah GHP Islamic Stock Fund?", "expected_chunk_id": 46},
    {"question": "What is the launch date of Alfalah GHP Islamic Dedicated Equity Fund?", "expected_chunk_id": 52},
    {"question": "What is the risk profile of Alfalah GHP Islamic Value Fund?", "expected_chunk_id": 58},
    {"question": "What is the management fee of Alfalah GHP Islamic Prosperity Planning Fund?", "expected_chunk_id": 104},
    {"question": "What is the launch date of Alfalah GHP Islamic Prosperity Planning Fund 2?", "expected_chunk_id": 113},
    {"question": "What is the risk profile of Alfalah Islamic Stable Return Fund?", "expected_chunk_id": 157},
    {"question": "What is the management fee of Alfalah Balochistan Islamic Pension Fund?", "expected_chunk_id": 149},
    {"question": "What is the launch date of Alfalah GOPB Islamic Pension Fund?", "expected_chunk_id": 141},
    {"question": "What is the risk profile of Alfalah GHP Islamic Pension Fund?", "expected_chunk_id": 122},
    {"question": "What is the management fee of Alfalah Islamic Asset Allocation Fund Plan 1?", "expected_chunk_id": 66},
    {"question": "What is the launch date of Alfalah Islamic KPK Employee Pension Fund?", "expected_chunk_id": 133},

    {"question": "What is the management fee of the amdani fund?", "expected_chunk_id": 16},
    {"question": "What is the risk profile of the money market fund?", "expected_chunk_id": 6},
    {"question": "What is the launch date of the sovereign fund?", "expected_chunk_id": 73},
    {"question": "Compare the management fee of Alfalah Islamic Money Market Fund and Alfalah Islamic Amdani Fund", "expected_chunk_id": [5, 6, 7, 8, 15, 16, 17, 18]},
    {"question": "What is the difference between the risk profile of Alfalah Islamic Money Market Fund and Alfalah Islamic Sovereign fund?", "expected_chunk_id": [5, 6, 7, 8, 72, 73, 74, 75]},
    {"question": "Compare the launch date of Alfalah Islamic Amdani Fund and Alfalah Islamic Sovereign fund", "expected_chunk_id": [15, 16, 17, 18, 72, 73, 74, 75]},

    {"question": "What is the July return of Alfalah Islamic Money Market Fund?", "expected_chunk_id": [9, 10]},
    {"question": "What is the FYTD return of Alfalah Islamic Amdani Fund?", "expected_chunk_id": [19, 20]},
    {"question": "What is the 365 days return of Alfalah Islamic Money Market Fund?", "expected_chunk_id": [9, 10]},
]

test_set = [
    {"question": item["question"], "expected_chunk_id": _wrap(item["expected_chunk_id"])}
    for item in _RAW_TEST_SET
]


# ============================================================
# LOAD FROZEN CHUNKS
# ============================================================

def load_frozen_chunks():
    if not os.path.exists(FROZEN_CHUNKS_PATH):
        print(f"ERROR: {FROZEN_CHUNKS_PATH} nahi mili. Pehle buildchunk.py chalayein.")
        exit()
    with open(FROZEN_CHUNKS_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    texts, chunk_ids, headings, sub_headings = [], [], [], []
    for item in raw:
        meta = item["metadata"]
        texts.append(item["page_content"])
        chunk_ids.append(meta.get("chunk_id"))
        headings.append(meta.get("main_heading", ""))
        sub_headings.append(meta.get("sub_heading", ""))

    return texts, chunk_ids, headings, sub_headings


def build_section_groups(chunk_ids, headings, sub_headings):


    groups = {}
    for cid, h, sh in zip(chunk_ids, headings, sub_headings):
        key = (h, sh)
        groups.setdefault(key, []).append(cid)

    chunk_to_group = {}
    split_sections = []
    for key, ids in groups.items():
        ids_sorted = sorted(ids)
        for cid in ids_sorted:
            chunk_to_group[cid] = ids_sorted
        if len(ids_sorted) > 1:
            split_sections.append((key, ids_sorted))

    return chunk_to_group, split_sections


def expand_expected_ids(expected_ids, chunk_to_group):
    if expected_ids is None:
        return None
    expanded = set()
    for eid in expected_ids:
        expanded.update(chunk_to_group.get(eid, [eid]))
    return sorted(expanded)


def embed_corpus(model_name, texts):
    print(f"\nLoading embedding model: {model_name}")
    embedder = HuggingFaceEmbeddings(model_name=model_name)
    print(f"Embedding {len(texts)} chunks with {model_name} ...")
    vectors = embedder.embed_documents(texts)
    return embedder, np.array(vectors, dtype=np.float32)


def cosine_top_k(query_vec, matrix, k):
    query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    norms = np.linalg.norm(matrix, axis=1) + 1e-10
    sims = (matrix @ query_vec) / norms
    top_idx = np.argsort(-sims)[:k]
    return top_idx, sims[top_idx]


def retrieve_for_question(question, embedder, all_vectors, chunk_ids, headings, k=TOP_K):

    all_funds = detect_all_funds(question)
    fund = all_funds[0] if all_funds else detect_fund(question)
    query_vec = np.array(embedder.embed_query(question), dtype=np.float32)

    if all_funds:
        mask = [i for i, h in enumerate(headings) if any(text_contains_fund(h, f) for f in all_funds)]
    elif fund:
        mask = [i for i, h in enumerate(headings) if text_contains_fund(h, fund)]
    else:
        mask = []

    if mask:
        sub_matrix = all_vectors[mask]
        sub_chunk_ids = [chunk_ids[i] for i in mask]
    else:
        sub_matrix = all_vectors
        sub_chunk_ids = chunk_ids

    top_idx, _ = cosine_top_k(query_vec, sub_matrix, min(k, len(sub_chunk_ids)))
    retrieved_ids = [sub_chunk_ids[i] for i in top_idx]

    # ---- PADDING: agar fund-specific pool itna chota tha ke k
    # poori nahi ho payi, to poore corpus se remaining slots bharo
    if len(retrieved_ids) < k:
        full_top_idx, _ = cosine_top_k(query_vec, all_vectors, len(chunk_ids))
        for idx in full_top_idx:
            cid = chunk_ids[idx]
            if cid not in retrieved_ids:
                retrieved_ids.append(cid)
            if len(retrieved_ids) == k:
                break

    return retrieved_ids, fund


def score_against_expected(retrieved_ids, expected_ids):
    if expected_ids is None:
        return None, None

    best_rank = None
    for eid in expected_ids:
        if eid in retrieved_ids:
            rank = retrieved_ids.index(eid) + 1
            if best_rank is None or rank < best_rank:
                best_rank = rank

    hit = best_rank is not None
    return hit, best_rank


def coverage_ratio(retrieved_ids, expected_ids):

    if not expected_ids:
        return None
    matched = len(set(expected_ids) & set(retrieved_ids))
    return matched / len(expected_ids)


def precision_ratio(retrieved_ids, expected_ids):
    if not expected_ids:
        return None
    if not retrieved_ids:
        return 0.0
    matched = len(set(expected_ids) & set(retrieved_ids))
    return matched / len(retrieved_ids)


def format_verdict(hit, rank):
    if hit is None:
        return "SKIP"
    return f"HIT @{rank}" if hit else "MISS"


def row_best_model(rank1, rank2):
    if rank1 is None and rank2 is None:
        return "-"
    if rank1 is None:
        return "model_2"
    if rank2 is None:
        return "model_1"
    if rank1 < rank2:
        return "model_1"
    if rank2 < rank1:
        return "model_2"
    return "Tie"


# ============================================================
# RUN COMPARISON
# ============================================================

def run():

    texts, chunk_ids, headings, sub_headings = load_frozen_chunks()
    print(f"Loaded {len(texts)} frozen chunks.")
    unique_headings = sorted(set(h for h in headings if h))
    print(f"Unique fund headings found: {len(unique_headings)}")

    # ---- Auto-detect split sections (section jo 2+ chunks mein bat gaye) ----
    chunk_to_group, split_sections = build_section_groups(chunk_ids, headings, sub_headings)
    if split_sections:
        print(f"\n{len(split_sections)} section(s) mile jo multiple chunks mein split hain:")
        for (h, sh), ids in split_sections:
            label = f"{h} / {sh}" if sh else h
            print(f"   - {label[:70]:<70} -> chunk_ids {ids}")
    else:
        print("\nKoi split section nahi mila -- har section 1 hi chunk mein fit ho gaya.")

    embedder_1, vectors_1 = embed_corpus(EMBEDDING_MODELS["model_1"], texts)
    embedder_2, vectors_2 = embed_corpus(EMBEDDING_MODELS["model_2"], texts)

    rows = []
    hits_1, hits_2 = 0, 0
    rr_1, rr_2 = [], []
    coverage_1_list, coverage_2_list = [], []
    precision_1_list, precision_2_list = [], []
    checkable = 0

    for item in test_set:

        question = item["question"]
        expected_ids = expand_expected_ids(item["expected_chunk_id"], chunk_to_group)

        retrieved_1, fund1 = retrieve_for_question(question, embedder_1, vectors_1, chunk_ids, headings)
        retrieved_2, fund2 = retrieve_for_question(question, embedder_2, vectors_2, chunk_ids, headings)

        hit1, rank1 = score_against_expected(retrieved_1, expected_ids)
        hit2, rank2 = score_against_expected(retrieved_2, expected_ids)

        cov1 = coverage_ratio(retrieved_1, expected_ids)
        cov2 = coverage_ratio(retrieved_2, expected_ids)
        prec1 = precision_ratio(retrieved_1, expected_ids)
        prec2 = precision_ratio(retrieved_2, expected_ids)

        if expected_ids is not None:
            checkable += 1
            hits_1 += int(bool(hit1))
            hits_2 += int(bool(hit2))
            rr_1.append(1 / rank1 if hit1 else 0.0)
            rr_2.append(1 / rank2 if hit2 else 0.0)
            coverage_1_list.append(cov1)
            coverage_2_list.append(cov2)
            precision_1_list.append(prec1)
            precision_2_list.append(prec2)

        row = {
            "question": question,
            "expected_chunk_id": expected_ids if expected_ids else "N/A",
            "detected_fund": fund1 or "-",
            "retrieved_model_1": retrieved_1,
            "retrieved_model_2": retrieved_2,
            "model_1": format_verdict(hit1, rank1),
            "model_2": format_verdict(hit2, rank2),
            "model_1_coverage": round(cov1, 4) if cov1 is not None else "N/A",
            "model_2_coverage": round(cov2, 4) if cov2 is not None else "N/A",
            "model_1_precision": round(prec1, 4) if prec1 is not None else "N/A",
            "model_2_precision": round(prec2, 4) if prec2 is not None else "N/A",
            "best_model": row_best_model(rank1, rank2) if expected_ids is not None else "-",
        }
        rows.append(row)

        # ---- CLEAR CONSOLE OUTPUT: expected + retrieved + recall + precision ----
        print("\n" + "-" * 70)
        print(f"Q: {question}")
        print(f"   Fund detected      : {fund1 or '-'}")
        print(f"   Expected chunk_id  : {row['expected_chunk_id']}")
        print(f"   Retrieved (model_1): {retrieved_1}   -> {row['model_1']}   "
              f"recall={row['model_1_coverage']}   precision={row['model_1_precision']}")
        print(f"   Retrieved (model_2): {retrieved_2}   -> {row['model_2']}   "
              f"recall={row['model_2_coverage']}   precision={row['model_2_precision']}")
        print(f"   Best model         : {row['best_model']}")

    os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)
    with open(OUTPUT_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "question", "expected_chunk_id", "detected_fund",
            "retrieved_model_1", "retrieved_model_2",
            "model_1", "model_2",
            "model_1_coverage", "model_2_coverage",
            "model_1_precision", "model_2_precision",
            "best_model",
        ])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"\nTable saved to: {OUTPUT_CSV_PATH}")

    hit_rate_1 = hits_1 / checkable if checkable else 0.0
    hit_rate_2 = hits_2 / checkable if checkable else 0.0
    mrr_1 = sum(rr_1) / checkable if checkable else 0.0
    mrr_2 = sum(rr_2) / checkable if checkable else 0.0
    avg_coverage_1 = sum(coverage_1_list) / checkable if checkable else 0.0
    avg_coverage_2 = sum(coverage_2_list) / checkable if checkable else 0.0
    avg_precision_1 = sum(precision_1_list) / checkable if checkable else 0.0
    avg_precision_2 = sum(precision_2_list) / checkable if checkable else 0.0

    # ---- COMPOSITE SCORE: Hit Rate, MRR, Recall(Coverage), Precision
    composite_1 = (hit_rate_1 + mrr_1 + avg_coverage_1 + avg_precision_1) / 4
    composite_2 = (hit_rate_2 + mrr_2 + avg_coverage_2 + avg_precision_2) / 4

    print("\n" + "=" * 70)
    print(f"Questions checkable : {checkable} (skipped: {len(test_set) - checkable})")
    print(f"{'Metric':<20}{'model_1':<15}{'model_2':<15}")
    print(f"{'Hit Rate':<20}{hit_rate_1:<15.2%}{hit_rate_2:<15.2%}")
    print(f"{'MRR':<20}{mrr_1:<15.3f}{mrr_2:<15.3f}")
    print(f"{'Avg Recall(Coverage)':<20}{avg_coverage_1:<15.2%}{avg_coverage_2:<15.2%}")
    print(f"{'Avg Precision':<20}{avg_precision_1:<15.2%}{avg_precision_2:<15.2%}")
    print(f"{'Composite Score':<20}{composite_1:<15.3f}{composite_2:<15.3f}")

    if composite_1 > composite_2:
        final_best = EMBEDDING_MODELS["model_1"] + "  (model_1)"
    elif composite_2 > composite_1:
        final_best = EMBEDDING_MODELS["model_2"] + "  (model_2)"
    else:
        final_best = "Tie"

    print(f"\nOVERALL BEST MODEL (based on Composite Score): {final_best}")
    print("=" * 70)


if __name__ == "__main__":
    run()