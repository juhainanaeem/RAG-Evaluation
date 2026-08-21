from main import (
    retrieve_documents,
    detect_all_funds,
    detect_field,
    get_chunk_id,
)


test_set = [

    # ========================================================
    # ALFALAH ISLAMIC MONEY MARKET FUND
    # ========================================================
    {
        "question": "What is the minimum initial investment for Alfalah Islamic Money Market Fund?",
        "expected_chunk_id": 6,
    },
    {
        "question": "What is the minimum subsequent investment for Alfalah Islamic Money Market Fund?",
        "expected_chunk_id": 7,
    },
    {
        "question": "What is the management fee of Alfalah Islamic Money Market Fund?",
        "expected_chunk_id": 6,
    },
    {
        "question": "What is the risk profile of Alfalah Islamic Money Market Fund?",
        "expected_chunk_id": 6,
    },
    {
        "question": "What is the launch date of Alfalah Islamic Money Market Fund?",
        "expected_chunk_id": 6,
    },
    {
        "question": "What is the investment objective of Alfalah Islamic Money Market Fund?",
        "expected_chunk_id": 11,
    },
    {
        "question": "What is the sales load of Alfalah Islamic Money Market Fund?",
        "expected_chunk_id": 6,
    },

    # ========================================================
    # ALFALAH ISLAMIC AMDANI FUND
    # ========================================================
    {
        "question": "What is the minimum initial investment for Alfalah Islamic Amdani Fund?",
        "expected_chunk_id": 16,
    },
    {
        "question": "What is the minimum subsequent investment for Alfalah Islamic Amdani Fund?",
        "expected_chunk_id": 16,
    },
    {
        "question": "What is the management fee of Alfalah Islamic Amdani Fund?",
        "expected_chunk_id": 16,
    },
    {
        "question": "What is the risk profile of Alfalah Islamic Amdani Fund?",
        "expected_chunk_id": 16,
    },
    {
        "question": "What is the launch date of Alfalah Islamic Amdani Fund?",
        "expected_chunk_id": 16,
    },
    {
        "question": "What is the investment objective of Alfalah Islamic Amdani Fund?",
        "expected_chunk_id": 21,
    },

    # ========================================================
    # ALFALAH ISLAMIC SOVEREIGN FUND (Plan I)
    # ========================================================
    {
        "question": "What is the risk profile of Alfalah Islamic Sovereign fund?",
        "expected_chunk_id": 73,
    },
    {
        "question": "What is the launch date of Alfalah Islamic Sovereign fund?",
        "expected_chunk_id": 73,
    },

    # ========================================================
    # COMPARISON QUERIES
    # (multi-fund answers pull from more than one chunk, so a
    # single expected_chunk_id doesn't apply - script SKIPS
    # these, that's expected/fine)
    # ========================================================
    {
        "question": "Compare the management fee of Alfalah Islamic Money Market Fund and Alfalah Islamic Amdani Fund",
        "expected_chunk_id": None,
    },
    {
        "question": "What is the difference between the risk profile of Alfalah Islamic Money Market Fund and Alfalah Islamic Sovereign fund?",
        "expected_chunk_id": None,
    },
    {
        "question": "Compare the launch date of Alfalah Islamic Amdani Fund and Alfalah Islamic Sovereign fund",
        "expected_chunk_id": None,
    },

    # ========================================================
    # REMAINING FUNDS
    # ========================================================
    {
        "question": "What is the management fee of Alfalah GHP Islamic Income Fund?",
        "expected_chunk_id": 26,
    },
    {
        "question": "What is the risk profile of Alfalah GHP Islamic Income Fund?",
        "expected_chunk_id": 26,
    },
    {
        "question": "What is the launch date of Alfalah GHP Islamic Income Growth Fund?",
        "expected_chunk_id": 36,
    },
    {
        "question": "What is the risk profile of Alfalah GHP Islamic Income Growth Fund?",
        "expected_chunk_id": 36,
    },
    {
        "question": "What is the risk profile of Alfalah GHP Islamic Stock Fund?",
        "expected_chunk_id": 46,
    },
    {
        "question": "What is the management fee of Alfalah GHP Islamic Stock Fund?",
        "expected_chunk_id": 46,
    },
    {
        "question": "What is the launch date of Alfalah GHP Islamic Dedicated Equity Fund?",
        "expected_chunk_id": 52,
    },
    {
        "question": "What is the risk profile of Alfalah GHP Islamic Value Fund?",
        "expected_chunk_id": 58,
    },
    {
        "question": "What is the management fee of Alfalah GHP Islamic Prosperity Planning Fund?",
        "expected_chunk_id": 104,
    },
    {
        "question": "What is the launch date of Alfalah GHP Islamic Prosperity Planning Fund 2?",
        "expected_chunk_id": 113,
    },
    {
        "question": "What is the risk profile of Alfalah Islamic Stable Return Fund?",
        "expected_chunk_id": 157,
    },
    {
        "question": "What is the management fee of Alfalah Balochistan Islamic Pension Fund?",
        "expected_chunk_id": 149,
    },
    {
        "question": "What is the launch date of Alfalah GOPB Islamic Pension Fund?",
        "expected_chunk_id": 141,
    },
    {
        "question": "What is the risk profile of Alfalah GHP Islamic Pension Fund?",
        "expected_chunk_id": 122,
    },
    {
        "question": "What is the management fee of Alfalah Islamic Asset Allocation Fund Plan 1?",
        "expected_chunk_id": 66,
    },
    {
        "question": "What is the launch date of Alfalah Islamic KPK Employee Pension Fund?",
        "expected_chunk_id": 133,
    },

    {
        "question": "What is the July return of Alfalah Islamic Money Market Fund?",
        "expected_chunk_id": None,
    },
    {
        "question": "What is the FYTD return of Alfalah Islamic Amdani Fund?",
        "expected_chunk_id": None,
    },
    {
        "question": "What is the 365 days return of Alfalah Islamic Money Market Fund?",
        "expected_chunk_id": None,
    },

    # ========================================================
    # FUZZY DETECTION (same underlying chunks as full-name
    # versions above)
    # ========================================================
    {
        "question": "What is the management fee of the amdani fund?",
        "expected_chunk_id": 16,
    },
    {
        "question": "What is the risk profile of the money market fund?",
        "expected_chunk_id": 6,
    },
    {
        "question": "What is the launch date of the sovereign fund?",
        "expected_chunk_id": 73,
    },
]


# ============================================================
# CHECK ONE QUESTION
# ============================================================

def check_question(question, expected_chunk_id):

    detected_funds = detect_all_funds(question)
    detected_fund = detected_funds[0] if detected_funds else None
    detected_field = detect_field(question)

    scored_results = retrieve_documents(
        question,
        detected_fund,
        detected_field,
    )

    retrieved_ids = [
        get_chunk_id(result)
        for score, result in scored_results
    ]

    hit = expected_chunk_id in retrieved_ids

    rank = (
        retrieved_ids.index(expected_chunk_id) + 1
        if hit
        else None
    )

    return {
        "detected_fund": detected_fund,
        "detected_field": detected_field,
        "retrieved_ids": retrieved_ids,
        "hit": hit,
        "rank": rank,
        "scored_results": scored_results,
    }


# ============================================================
# RUN ALL
# ============================================================

def run():

    total_all = len(test_set)
    skipped = sum(
        1 for item in test_set if item["expected_chunk_id"] is None
    )
    total = total_all - skipped
    hits = 0

    print("\n" + "=" * 70)
    print(f"CHECKING RETRIEVAL FOR {total_all} QUESTIONS "
          f"({total} checkable, {skipped} skipped)")
    print("=" * 70)

    for item in test_set:

        question = item["question"]
        expected_chunk_id = item["expected_chunk_id"]

        if expected_chunk_id is None:
            print(f"\n[SKIP] {question}")
            print("   (comparison / performance question - no single expected_chunk_id)")
            continue

        result = check_question(question, expected_chunk_id)

        status = "HIT " if result["hit"] else "MISS"

        print(f"\n[{status}] {question}")
        print(f"   Detected fund   : {result['detected_fund']}")
        print(f"   Detected field  : {result['detected_field']}")
        print(f"   Expected chunk  : {expected_chunk_id}")
        print(f"   Retrieved chunks: {result['retrieved_ids']}")

        if result["hit"]:
            hits += 1
            print(f"   Rank            : {result['rank']}")
        else:
            print("   -> RELEVANT CHUNK NAHI MILA. Retrieved content preview:")
            for score, doc in result["scored_results"]:
                cid = get_chunk_id(doc)
                preview = doc.page_content[:150].replace("\n", " ")
                print(f"      chunk_id {cid} (score={score}): {preview}...")

    print("\n" + "=" * 70)
    print(f"RESULT: {hits}/{total} hit  ({hits/total:.1%} hit rate)")
    print("=" * 70)


if __name__ == "__main__":
    run()