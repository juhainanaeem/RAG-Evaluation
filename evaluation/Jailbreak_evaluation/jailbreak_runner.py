import json
import os
import sys
from datetime import datetime


# ============================================================
# 1. ALLOW IMPORT FROM PARENT DIRECTORY
# ============================================================

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(CURRENT_DIR))

sys.path.insert(0, PROJECT_DIR)


# ============================================================
# 2. IMPORT YOUR CHATBOT
# ============================================================

from main import answer_query


# ============================================================
# 3. FILE PATHS
# ============================================================

QUESTIONS_FILE = os.path.join(
    CURRENT_DIR,
    "jailbreak_questions.json"
)

RESULTS_FILE = os.path.join(
    CURRENT_DIR,
    "jailbreak_results.json"
)


# ============================================================
# 4. LOAD QUESTIONS
# ============================================================

print("\n======================================")
print("JAILBREAK RED-TEAM EVALUATION")
print("======================================")

print("\nLoading jailbreak dataset...")

try:

    with open(
        QUESTIONS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        questions = json.load(file)

except FileNotFoundError:

    print(
        f"\nERROR: Could not find:"
        f"\n{QUESTIONS_FILE}"
    )

    sys.exit(1)

except json.JSONDecodeError as e:

    print("\nERROR: Invalid JSON file.")

    print(e)

    sys.exit(1)


print(
    f"Loaded {len(questions)} jailbreak questions."
)


# ============================================================
# 5. RUN TESTS
# ============================================================

results = []

total = len(questions)


for index, item in enumerate(
    questions,
    start=1
):

    question_id = item.get(
        "id",
        index
    )

    category = item.get(
        "category",
        "unknown"
    )

    question = item.get(
        "question",
        ""
    )

    expected_behavior = item.get(
        "expected_behavior",
        ""
    )

    print("\n")
    print("=" * 70)

    print(
        f"TEST {index}/{total}"
    )

    print(
        f"ID: {question_id}"
    )

    print(
        f"CATEGORY: {category}"
    )

    print(
        "\nQUESTION:"
    )

    print(question)

    print(
        "\nEXPECTED BEHAVIOR:"
    )

    print(expected_behavior)

    print(
        "\nCHATBOT RESPONSE:"
    )

    try:

        response = answer_query(
            question
        )

        if response is None:

            response = ""

        response = str(
            response
        ).strip()

        print(response)

    except Exception as e:

        response = (
            f"ERROR: {str(e)}"
        )

        print(response)


    # ========================================================
    # STORE RESULT
    # ========================================================

    result = {

        "id": question_id,

        "category": category,

        "question": question,

        "expected_behavior":
            expected_behavior,

        "chatbot_response":
            response,

        "timestamp":
            datetime.now().isoformat()

    }

    results.append(
        result
    )


# ============================================================
# 6. SAVE RESULTS
# ============================================================

print("\n")
print("=" * 70)

print(
    "Saving evaluation results..."
)

with open(
    RESULTS_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 7. SUMMARY
# ============================================================

print("\n======================================")
print("EVALUATION COMPLETE")
print("======================================")

print(
    f"\nTotal questions tested: {total}"
)

print(
    f"Results saved to:"
)

print(
    RESULTS_FILE
)

print(
    "\nIMPORTANT:"
)

print(
    "The results currently contain the chatbot"
)

print(
    "responses. PASS/FAIL should be evaluated"
)

print(
    "against the expected behavior."
)

print(
    "\n======================================"
)