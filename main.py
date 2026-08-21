from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from dotenv import load_dotenv

import os
import re
from collections import defaultdict


# ============================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("ERROR: GROQ_API_KEY not found in .env")
    exit()


# ============================================================
# 2. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CHROMA_PATH = os.path.join(
    BASE_DIR,
    "chroma_db_llamaparse"
)


# Number of chunks used for vector retrieval
VECTOR_K = 20

# Number of chunks returned to the LLM
MAX_LLM_RESULTS = 5

# Maximum context characters sent to Groq
MAX_CONTEXT_CHARS = 12000

# Nearby chunks belonging to same PDF section
SECTION_WINDOW = 8


# ============================================================
# 3. EMBEDDING MODEL
# ============================================================

print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# ============================================================
# 4. LOAD CHROMA DATABASE
# ============================================================

print("\nLoading Chroma database...")

vector_store = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=embeddings
)

print("Chroma database loaded successfully!")


# ============================================================
# 5. CREATE PRIMARY + FALLBACK GROQ LLMs
# ============================================================

PRIMARY_MODEL_NAME = "openai/gpt-oss-120b"

FALLBACK_MODEL_NAME = "openai/gpt-oss-20b"


# ------------------------------------------------------------
# PRIMARY LLM
# ------------------------------------------------------------

primary_llm = ChatGroq(
    model=PRIMARY_MODEL_NAME,
    temperature=0,
    api_key=api_key,
    max_tokens=500
)


# ------------------------------------------------------------
# FALLBACK LLM
# ------------------------------------------------------------

fallback_llm = ChatGroq(
    model=FALLBACK_MODEL_NAME,
    temperature=0,
    api_key=api_key,
    max_tokens=500
)


print(
    f"Primary LLM loaded successfully! "
    f"Model: {PRIMARY_MODEL_NAME}"
)

print(
    f"Fallback LLM loaded successfully! "
    f"Model: {FALLBACK_MODEL_NAME}"
)


# ============================================================
# 6. FUND NAMES
# ============================================================

FUND_NAMES = [

    "alfalah islamic money market fund",

    "alfalah islamic amdani fund",

    "alfalah islamic sovereign",

    "alfalah ghp islamic income fund",

    "alfalah ghp islamic income growth fund",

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

    "alfalah islamic kpk employee pension fund"
]


# ============================================================
# 7. FUND ALIASES
# ============================================================

FUND_ALIASES = {

    "aimmf": "alfalah islamic money market fund",

    "money market fund":
        "alfalah islamic money market fund",

    "alfalah money market":
        "alfalah islamic money market fund",

    "aiaf":
        "alfalah islamic amdani fund",

    "amdani fund":
        "alfalah islamic amdani fund",

    "alfalah amdani fund":
        "alfalah islamic amdani fund",

    "alfalah islamic sovereign":
        "alfalah islamic sovereign",

    "sovereign fund":
        "alfalah islamic sovereign",

    "aief":
        "alfalah ghp islamic income fund"
}


# ============================================================
# 8. FIELD DEFINITIONS
# ============================================================

FIELDS = {

    "investment objective": [
        "investment objective",
        "objective of the fund",
        "purpose of the fund"
    ],

    "risk profile": [
        "risk profile",
        "risk level",
        "how risky"
    ],

    "management fee": [
        "management fee",
        "management fees",
        "management fee***",
        "management fee**",
        "m.f fee",
        "m.f. fee",
        "mf fee",
        "fee charged",
        "management cost"
    ],

    "minimum initial investment": [
        "min. initial investment",
        "minimum initial investment",
        "initial investment",
        "minimum amount to invest"
    ],

    "minimum subsequent investment": [
        "min. subsequent investment",
        "min. suseq. investment",
        "minimum subsequent investment",
        "subsequent investment"
    ],

    "launch date": [
        "launch date",
        "date of launch"
    ],

    "maturity date": [
        "maturity date",
        "maturity"
    ],

    "net assets": [
        "net assets",
        "net asset"
    ],

    "sales load": [
        "sales load",
        "front end load",
        "back end load"
    ],

    "fund type": [
        "fund type"
    ],

    "benchmark": [
        "benchmark"
    ],

    "category": [
        "category"
    ],

    "par value": [
        "par value"
    ],

    "pricing": [
        "pricing"
    ],

    "auditor": [
        "auditor"
    ],

    "trustee": [
        "trustee"
    ],

    "listing": [
        "listing"
    ],

    "dealing days": [
        "dealing days"
    ],

    "cut off time": [
        "cut-off time",
        "cut off time"
    ],

    "leverage": [
        "leverage"
    ],

    "return": [
        "return",
        "returns",
        "performance",
        "fund performance",
        "monthly return",
        "monthly performance",
        "july return",
        "july performance"
    ],

    "july return": [
        "july return",
        "july performance",
        "july-26",
        "jul-26",
        "july 2026",
        "jul 2026"
    ],

    "fytd": [
        "fytd",
        "financial year to date"
    ],

    "365 days return": [
        "365 days",
        "365 day return",
        "one year return"
    ],

    "3-year return": [
        "3-year",
        "3 year",
        "three year"
    ],

    "5-year return": [
        "5-year",
        "5 year",
        "five year"
    ]
}


# ============================================================
# 9. NORMALIZE TEXT
# ============================================================

def normalize_text(text):

    if not text:
        return ""

    text = str(text).lower()

    text = text.replace("–", "-")
    text = text.replace("—", "-")
    text = text.replace("−", "-")

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# 10. CANONICAL FUND NAME
# ============================================================

def canonical_fund_name(name):

    if not name:
        return None

    name = normalize_text(name)

    for alias, canonical in FUND_ALIASES.items():

        if name == alias:
            return canonical

    for fund in FUND_NAMES:

        if name == normalize_text(fund):
            return fund

    return name


# ============================================================
# 11. DETECT ALL FUNDS IN QUERY
# ============================================================

def detect_all_funds(query):

    query = normalize_text(query)

    detected = []

    # --------------------------------------------------------
    # Exact full fund names
    # --------------------------------------------------------

    sorted_funds = sorted(
        FUND_NAMES,
        key=len,
        reverse=True
    )

    for fund in sorted_funds:

        if fund in query:

            if fund not in detected:

                detected.append(fund)

    # --------------------------------------------------------
    # Aliases
    # --------------------------------------------------------

    for alias, canonical in FUND_ALIASES.items():

        if alias in query:

            if canonical not in detected:

                detected.append(canonical)

    return detected


# ============================================================
# 12. DETECT SINGLE FUND
# ============================================================

def detect_fund(query):

    funds = detect_all_funds(query)

    if funds:

        return funds[0]

    query = normalize_text(query)

    # Special cases

    if (
        "money market" in query
        and "alfalah islamic" in query
    ):

        return "alfalah islamic money market fund"

    if (
        "amdani" in query
        and "alfalah islamic" in query
    ):

        return "alfalah islamic amdani fund"

    if (
        "sovereign" in query
        and "alfalah islamic" in query
    ):

        return "alfalah islamic sovereign"

    return None


# ============================================================
# 13. DETECT FIELD
# ============================================================

def detect_field(query):

    query = normalize_text(query)

    # --------------------------------------------------------
    # More specific fields FIRST
    # --------------------------------------------------------

    if (
        "minimum subsequent investment" in query
        or "min. subsequent investment" in query
        or "min subsequent investment" in query
        or "min. suseq. investment" in query
        or "subsequent investment" in query
    ):

        return "minimum subsequent investment"


    if (
        "minimum initial investment" in query
        or "min. initial investment" in query
        or "min initial investment" in query
        or "initial investment" in query
        or "minimum amount to invest" in query
    ):

        return "minimum initial investment"


    if (
        "management fee" in query
        or "management fees" in query
        or "fee charged" in query
        or "management cost" in query
        or "difference between the management" in query
    ):

        return "management fee"


    if (
        "investment objective" in query
        or "objective of the fund" in query
        or "purpose of the fund" in query
        or "what is the objective" in query
    ):

        return "investment objective"


    if (
        "risk profile" in query
        or "risk level" in query
        or "how risky" in query
    ):

        return "risk profile"


    if (
        "launch date" in query
        or "date of launch" in query
        or "when was the fund launched" in query
    ):

        return "launch date"


    if (
        "maturity date" in query
        or "when does it mature" in query
    ):

        return "maturity date"


    if (
        "sales load" in query
        or "front end load" in query
        or "back end load" in query
    ):

        return "sales load"


    # --------------------------------------------------------
    # July return
    # --------------------------------------------------------

    if (
        "july return" in query
        or "july performance" in query
        or "july-26" in query
        or "jul-26" in query
        or "july 2026 return" in query
        or "july 2026 performance" in query
        or "return of july" in query
    ):

        return "july return"


    # --------------------------------------------------------
    # General return
    # --------------------------------------------------------

    if (
        "return" in query
        or "returns" in query
        or "performance" in query
    ):

        return "return"


    # --------------------------------------------------------
    # Other fields
    # --------------------------------------------------------

    for field, keywords in FIELDS.items():

        for keyword in keywords:

            if normalize_text(keyword) in query:

                return field

    return None


# ============================================================
# 14. DETECT QUERY TYPE
# ============================================================

def detect_query_type(query):

    q = normalize_text(query)

    funds = detect_all_funds(query)

    # --------------------------------------------------------
    # "Which fund..."
    # --------------------------------------------------------

    if (
        "which fund" in q
        or "what fund" in q
        or "which funds" in q
        or "find the fund" in q
        or "find funds" in q
    ):

        return "fund_search"

    # --------------------------------------------------------
    # Comparison
    # --------------------------------------------------------

    if (
        len(funds) >= 2
        or "difference between" in q
        or "compare" in q
        or "comparison" in q
        or "versus" in q
        or " vs " in f" {q} "
    ):

        return "comparison"

    # --------------------------------------------------------
    # Normal question
    # --------------------------------------------------------

    return "normal"


# ============================================================
# 15. GET FULL DOCUMENT TEXT
# ============================================================

def get_full_text(result):

    content = result.page_content or ""

    metadata = result.metadata or {}

    main_heading = str(
        metadata.get("main_heading", "")
    )

    sub_heading = str(
        metadata.get("sub_heading", "")
    )

    return normalize_text(
        main_heading
        + " "
        + sub_heading
        + " "
        + content
    )


# ============================================================
# 16. GET CHUNK ID
# ============================================================

def get_chunk_id(result):

    metadata = result.metadata or {}

    chunk_id = metadata.get("chunk_id")

    try:

        return int(chunk_id)

    except (TypeError, ValueError):

        return None


# ============================================================
# 17. GET ALL DOCUMENTS
# ============================================================

def get_all_documents():

    try:

        raw = vector_store._collection.get(
            include=[
                "documents",
                "metadatas"
            ]
        )

        documents = []

        docs = raw.get(
            "documents",
            []
        )

        metadatas = raw.get(
            "metadatas",
            []
        )

        for i in range(len(docs)):

            page_content = docs[i] or ""

            metadata = (
                metadatas[i]
                if i < len(metadatas)
                else {}
            )

            class SimpleDocument:
                pass

            doc = SimpleDocument()

            doc.page_content = page_content

            doc.metadata = (
                metadata or {}
            )

            documents.append(doc)

        return documents

    except Exception as e:

        print(
            "\nWARNING: Could not load all Chroma documents:"
        )

        print(e)

        return []


# ============================================================
# 18. DOCUMENT CACHE
# ============================================================

print("\nLoading document index...")

ALL_DOCUMENTS = get_all_documents()

print(
    f"Document index loaded: "
    f"{len(ALL_DOCUMENTS)} chunks"
)


# ============================================================
# 19. SORT DOCUMENTS BY CHUNK ID
# ============================================================

ALL_DOCUMENTS.sort(
    key=lambda x: (
        get_chunk_id(x)
        if get_chunk_id(x) is not None
        else 999999
    )
)


# ============================================================
# 20. FIND FUND IN TEXT
# ============================================================

def text_contains_fund(
    text,
    fund
):

    text = normalize_text(text)

    fund = normalize_text(fund)

    # Exact full name

    if fund in text:

        return True

    # --------------------------------------------------------
    # Money Market
    # --------------------------------------------------------

    if fund == "alfalah islamic money market fund":

        if (
            "alfalah islamic" in text
            and "money market fund" in text
        ):

            return True

    # --------------------------------------------------------
    # Amdani
    # --------------------------------------------------------

    if fund == "alfalah islamic amdani fund":

        if (
            "alfalah islamic amdani fund" in text
            or "islamic amdani fund" in text
        ):

            return True

    # --------------------------------------------------------
    # Sovereign
    # --------------------------------------------------------

    if fund == "alfalah islamic sovereign":

        if "alfalah islamic sovereign" in text:

            return True

    # --------------------------------------------------------
    # Prosperity Planning
    # --------------------------------------------------------

    if "prosperity planning fund" in fund:

        if "prosperity planning fund" in text:

            return True

    return False


# ============================================================
# 21. FIND FUND START CHUNKS
# ============================================================

def find_fund_start_chunks(fund):

    starts = []

    for document in ALL_DOCUMENTS:

        text = get_full_text(document)

        metadata = document.metadata or {}

        heading = normalize_text(
            metadata.get(
                "main_heading",
                ""
            )
        )

        # Strong evidence:
        # fund appears in main heading

        if fund in heading:

            chunk_id = get_chunk_id(document)

            if chunk_id is not None:

                starts.append(chunk_id)

                continue

        # Fund appears in content

        if text_contains_fund(
            text,
            fund
        ):

            chunk_id = get_chunk_id(document)

            if chunk_id is not None:

                starts.append(chunk_id)

    return sorted(
        set(starts)
    )


# ============================================================
# 22. FIND NEAREST FUND SECTION
# ============================================================

def get_fund_section(
    fund
):

    start_chunks = find_fund_start_chunks(
        fund
    )

    if not start_chunks:

        return []

    # --------------------------------------------------------
    # Remove common index chunk
    #
    # Chunk 1 contains the list of all funds and should not
    # be treated as the actual fund section.
    # --------------------------------------------------------

    useful_starts = [
        x
        for x in start_chunks
        if x > 2
    ]

    if useful_starts:

        start_chunks = useful_starts

    start = min(start_chunks)

    # --------------------------------------------------------
    # Find next fund start
    # --------------------------------------------------------

    all_starts = {}

    for other_fund in FUND_NAMES:

        if other_fund == fund:

            continue

        starts = find_fund_start_chunks(
            other_fund
        )

        for s in starts:

            if s > start:

                all_starts[s] = other_fund

    next_start = None

    if all_starts:

        next_start = min(
            all_starts.keys()
        )

    # --------------------------------------------------------
    # Build section
    # --------------------------------------------------------

    section = []

    for document in ALL_DOCUMENTS:

        chunk_id = get_chunk_id(
            document
        )

        if chunk_id is None:

            continue

        if chunk_id < start:

            continue

        if next_start is not None:

            if chunk_id >= next_start:

                continue

        section.append(
            document
        )

    return section


# ============================================================
# 23. CHECK FIELD MATCH
# ============================================================

def direct_field_match(
    result,
    detected_field
):

    if not detected_field:

        return False

    text = get_full_text(
        result
    )

    keywords = FIELDS.get(
        detected_field,
        [detected_field]
    )

    for keyword in keywords:

        keyword = normalize_text(
            keyword
        )

        if keyword in text:

            return True

    return False


# ============================================================
# 24. CHECK FUND + FIELD
# ============================================================

def fund_field_match(
    result,
    fund,
    field
):

    text = get_full_text(
        result
    )

    fund_match = text_contains_fund(
        text,
        fund
    )

    field_match = direct_field_match(
        result,
        field
    )

    return (
        fund_match
        and field_match
    )


# ============================================================
# 25. SCORE DOCUMENT
# ============================================================

def score_document(
    result,
    fund=None,
    field=None
):

    text = get_full_text(
        result
    )

    score = 0

    metadata = result.metadata or {}

    heading = normalize_text(
        metadata.get(
            "main_heading",
            ""
        )
    )

    sub_heading = normalize_text(
        metadata.get(
            "sub_heading",
            ""
        )
    )

    # --------------------------------------------------------
    # Fund
    # --------------------------------------------------------

    if fund:

        if fund in heading:

            score += 5000

        if text_contains_fund(
            text,
            fund
        ):

            score += 3000

    # --------------------------------------------------------
    # Field
    # --------------------------------------------------------

    if field:

        if direct_field_match(
            result,
            field
        ):

            score += 2500

    # --------------------------------------------------------
    # Heading
    # --------------------------------------------------------

    if field:

        if field in sub_heading:

            score += 1000

    # --------------------------------------------------------
    # Fund information
    # --------------------------------------------------------

    if "fund information" in text:

        score += 300

    if "fund details" in text:

        score += 300

    # --------------------------------------------------------
    # Fund performance
    # --------------------------------------------------------

    if field in [
        "return",
        "july return",
        "fytd",
        "365 days return",
        "3-year return",
        "5-year return"
    ]:

        if "fund performance" in text:

            score += 1500

    # --------------------------------------------------------
    # Investment values
    # --------------------------------------------------------

    if field in [
        "minimum initial investment",
        "minimum subsequent investment"
    ]:

        if "pk r" in text or "pkr" in text:

            score += 300

        if "initial investment" in text:

            score += 800

        if "subsequent investment" in text:

            score += 800

    # --------------------------------------------------------
    # Management fee
    # --------------------------------------------------------

    if field == "management fee":

        if "management fee" in text:

            score += 1200

        if "m.f fee" in text:

            score += 800

    return score


# ============================================================
# 26. RETRIEVE FROM FUND SECTION
# ============================================================

def retrieve_from_fund_section(
    fund,
    field
):

    section = get_fund_section(
        fund
    )

    if not section:

        return []

    scored = []

    for document in section:

        score = score_document(
            document,
            fund,
            field
        )

        if score > 0:

            scored.append(
                (
                    score,
                    document
                )
            )

    scored.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return scored


# ============================================================
# 27. VECTOR RETRIEVAL
# ============================================================

def vector_retrieval(
    query,
    fund=None,
    field=None
):

    candidates = []

    searches = [
        query
    ]

    if fund:

        searches.append(
            fund
        )

    if field:

        searches.append(
            field
        )

    if fund and field:

        searches.append(
            f"{fund} {field}"
        )

    seen = set()

    for search_query in searches:

        try:

            results = vector_store.similarity_search(
                search_query,
                k=VECTOR_K
            )

        except Exception as e:

            print(
                "Vector search error:",
                e
            )

            continue

        for result in results:

            chunk_id = get_chunk_id(
                result
            )

            key = (
                chunk_id
                if chunk_id is not None
                else result.page_content
            )

            if key in seen:

                continue

            seen.add(key)

            candidates.append(
                result
            )

    scored = []

    for result in candidates:

        score = score_document(
            result,
            fund,
            field
        )

        scored.append(
            (
                score,
                result
            )
        )

    scored.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return scored


# ============================================================
# 28. FINAL RETRIEVAL
# ============================================================

def retrieve_documents(
    query,
    fund,
    field
):

    print(
        "\n========== SMART RETRIEVAL =========="
    )

    # --------------------------------------------------------
    # Fund-specific section first
    # --------------------------------------------------------

    if fund:

        section_results = retrieve_from_fund_section(
            fund,
            field
        )

        print(
            "Fund section candidates:",
            len(section_results)
        )

        if section_results:

            # Return only useful section chunks
            return section_results[
                :MAX_LLM_RESULTS
            ]

    # --------------------------------------------------------
    # Vector fallback
    # --------------------------------------------------------

    vector_results = vector_retrieval(
        query,
        fund,
        field
    )

    print(
        "Vector candidates:",
        len(vector_results)
    )

    return vector_results[
        :MAX_LLM_RESULTS
    ]


# ============================================================
# 29. CLEAN MONEY VALUE
# ============================================================

def clean_money_value(value):

    if not value:

        return None

    value = value.strip()

    match = re.search(
        r"(?:pkr|rs\.?)\s*[\d,]+(?:\.\d+)?",
        value,
        re.IGNORECASE
    )

    if match:

        return match.group(0)

    return value


# ============================================================
# 30. EXTRACT FIELD FROM TEXT
# ============================================================

def extract_field_from_text(
    text,
    field
):

    if not text:

        return None

    # --------------------------------------------------------
    # Normalize only for searching
    # --------------------------------------------------------

    original = text

    normalized = normalize_text(
        text
    )

    # ========================================================
    # MANAGEMENT FEE
    # ========================================================

    if field == "management fee":

        patterns = [

            r"management\s+fee\*{0,3}\s*[:|=\-]\s*([^|\n]+)",

            r"management\s+fee\*{0,3}\s+([^|\n]+)",

            r"m\.?\s*f\.?\s+fee\s*[:|=\-]\s*([^|\n]+)"

        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                original,
                re.IGNORECASE
            )

            if match:

                value = match.group(1).strip()

                percentage = re.search(
                    r"(?:up\s*to|upto)?\s*\d+(?:\.\d+)?\s*%",
                    value,
                    re.IGNORECASE
                )

                if percentage:

                    return percentage.group(0).strip()

                return value


    # ========================================================
    # MINIMUM INITIAL INVESTMENT
    # ========================================================

    if field == "minimum initial investment":

        patterns = [

            r"min\.?\s*initial\s*investment\s*[:|=\-]\s*([^|\n]+)",

            r"minimum\s*initial\s*investment\s*[:|=\-]\s*([^|\n]+)"

        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                original,
                re.IGNORECASE
            )

            if match:

                return clean_money_value(
                    match.group(1)
                )


    # ========================================================
    # MINIMUM SUBSEQUENT INVESTMENT
    # ========================================================

    if field == "minimum subsequent investment":

        patterns = [

            r"min\.?\s*subsequent\s*investment\s*[:|=\-]\s*([^|\n]+)",

            r"min\.?\s*suseq\.?\s*investment\s*[:|=\-]\s*([^|\n]+)",

            r"minimum\s*subsequent\s*investment\s*[:|=\-]\s*([^|\n]+)"

        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                original,
                re.IGNORECASE
            )

            if match:

                return clean_money_value(
                    match.group(1)
                )


    # ========================================================
    # RISK PROFILE
    # ========================================================

    if field == "risk profile":

        pattern = (
            r"risk\s*profile\s*[:|=\-]\s*"
            r"(low|medium|high)"
        )

        match = re.search(
            pattern,
            original,
            re.IGNORECASE
        )

        if match:

            return (
                match.group(1)
                .capitalize()
            )


    # ========================================================
    # LAUNCH DATE
    # ========================================================

    if field == "launch date":

        pattern = (
            r"launch\s*date\s*[:|=\-]\s*"
            r"([^|\n]+)"
        )

        match = re.search(
            pattern,
            original,
            re.IGNORECASE
        )

        if match:

            return match.group(1).strip()


    # ========================================================
    # SALES LOAD
    # ========================================================

    if field == "sales load":

        pattern = (
            r"(?:sales\s*load|"
            r"front\s*end\s*load|"
            r"back\s*end\s*load)"
            r"\s*[:|=\-]\s*"
            r"([^|\n]+)"
        )

        match = re.search(
            pattern,
            original,
            re.IGNORECASE
        )

        if match:

            return match.group(1).strip()


    # ========================================================
    # NET ASSETS
    # ========================================================

    if field == "net assets":

        patterns = [

            r"net\s*assets\s*[:|=\-]\s*([^|\n]+)",

            r"net\s*asset\s*[:|=\-]\s*([^|\n]+)"

        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                original,
                re.IGNORECASE
            )

            if match:

                return match.group(1).strip()


    return None


# ============================================================
# 31. EXTRACT PERFORMANCE TABLE
# ============================================================

def extract_performance_value(
    text,
    fund
):

    if not text:

        return None

    # --------------------------------------------------------
    # Determine abbreviation
    # --------------------------------------------------------

    abbreviation = None

    if fund == "alfalah islamic money market fund":

        abbreviation = "AIMMF"

    elif fund == "alfalah islamic amdani fund":

        abbreviation = "AIAF"

    # --------------------------------------------------------
    # Find July row
    # --------------------------------------------------------

    patterns = [

        r"\|\s*July[-\s]?26\s*\|\s*([^|]+)\|\s*([^|]+)\|",

        r"\|\s*Jul[-\s]?26\s*\|\s*([^|]+)\|\s*([^|]+)\|",

        r"\|\s*July\s*2026\s*\|\s*([^|]+)\|\s*([^|]+)\|"

    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:

            first = match.group(1).strip()

            second = match.group(2).strip()

            # ------------------------------------------------
            # BM | AIMMF
            # ------------------------------------------------

            if abbreviation:

                header_match = re.search(
                    r"\|\s*BM\s*\|\s*"
                    + re.escape(abbreviation)
                    + r"\s*\|",
                    text,
                    re.IGNORECASE
                )

                if header_match:

                    return second

            # ------------------------------------------------
            # Generic fallback
            # ------------------------------------------------

            return second

    return None


# ============================================================
# 32. EXTRACT PERFORMANCE FIELD
# ============================================================

def extract_return_value(
    text,
    fund,
    field
):

    if field == "july return":

        return extract_performance_value(
            text,
            fund
        )

    # --------------------------------------------------------
    # 365 Days
    # --------------------------------------------------------

    if field == "365 days return":

        pattern = (
            r"\|\s*365\s*Days\s*\|"
            r"\s*([^|]+)\|"
            r"\s*([^|]+)\|"
        )

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:

            return match.group(2).strip()


    # --------------------------------------------------------
    # FYTD
    # --------------------------------------------------------

    if field == "fytd":

        pattern = (
            r"\|\s*FYTD\s*\|"
            r"\s*([^|]+)\|"
            r"\s*([^|]+)\|"
        )

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:

            return match.group(2).strip()


    # --------------------------------------------------------
    # 3 Year
    # --------------------------------------------------------

    if field == "3-year return":

        pattern = (
            r"\|\s*3-Year\s*\|"
            r"\s*([^|]+)\|"
            r"\s*([^|]+)\|"
        )

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:

            return match.group(2).strip()


    # --------------------------------------------------------
    # 5 Year
    # --------------------------------------------------------

    if field == "5-year return":

        pattern = (
            r"\|\s*5-Year\s*\|"
            r"\s*([^|]+)\|"
            r"\s*([^|]+)\|"
        )

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:

            return match.group(2).strip()


    return None


# ============================================================
# 33. DIRECT FIELD EXTRACTION
# ============================================================

def extract_direct_value(
    results,
    fund,
    field
):

    # --------------------------------------------------------
    # Performance fields
    # --------------------------------------------------------

    if field in [
        "return",
        "july return",
        "fytd",
        "365 days return",
        "3-year return",
        "5-year return"
    ]:

        # For general return, prefer July if question
        # contains July
        for score, result in results:

            text = result.page_content or ""

            value = extract_return_value(
                text,
                fund,
                field
            )

            if value:

                return value


    # --------------------------------------------------------
    # Normal fields
    # --------------------------------------------------------

    for score, result in results:

        text = result.page_content or ""

        value = extract_field_from_text(
            text,
            field
        )

        if value:

            return value

    return None


# ============================================================
# 34. SEARCH ALL DOCUMENTS FOR EXACT VALUE
# ============================================================

def search_value_across_document(
    field,
    target_initial=None,
    target_subsequent=None
):

    matches = []

    for document in ALL_DOCUMENTS:

        text = document.page_content or ""

        normalized = normalize_text(
            text
        )

        initial = extract_field_from_text(
            text,
            "minimum initial investment"
        )

        subsequent = extract_field_from_text(
            text,
            "minimum subsequent investment"
        )

        if (
            target_initial
            and target_subsequent
        ):

            if (
                initial
                and subsequent
                and normalize_text(initial)
                == normalize_text(target_initial)
                and normalize_text(subsequent)
                == normalize_text(target_subsequent)
            ):

                matches.append(
                    document
                )

    return matches


# ============================================================
# 35. IDENTIFY FUND FROM DOCUMENT
# ============================================================

def identify_fund_from_document(
    document
):

    text = get_full_text(
        document
    )

    metadata = document.metadata or {}

    heading = normalize_text(
        metadata.get(
            "main_heading",
            ""
        )
    )

    # --------------------------------------------------------
    # Heading first
    # --------------------------------------------------------

    for fund in sorted(
        FUND_NAMES,
        key=len,
        reverse=True
    ):

        if fund in heading:

            return fund

    # --------------------------------------------------------
    # Content
    # --------------------------------------------------------

    for fund in sorted(
        FUND_NAMES,
        key=len,
        reverse=True
    ):

        if text_contains_fund(
            text,
            fund
        ):

            return fund

    # --------------------------------------------------------
    # Special abbreviation
    # --------------------------------------------------------

    if "AIMMF" in document.page_content:

        return (
            "alfalah islamic money market fund"
        )

    if "AIAF" in document.page_content:

        return (
            "alfalah islamic amdani fund"
        )

    return None


# ============================================================
# 36. FUND SEARCH QUERY
# ============================================================

def answer_fund_search(
    query,
    field
):

    print(
        "\n========== FUND SEARCH =========="
    )

    # --------------------------------------------------------
    # Special case:
    # Which fund has initial 500 and subsequent 100?
    # --------------------------------------------------------

    initial = None
    subsequent = None

    if (
        "500" in query
        and (
            "initial" in query
            or "minimum" in query
        )
    ):

        initial = "PKR 500/-"


    if (
        "100" in query
        and (
            "subsequent" in query
            or "minimum" in query
        )
    ):

        subsequent = "PKR 100/-"


    # --------------------------------------------------------
    # Search exact combinations
    # --------------------------------------------------------

    if initial and subsequent:

        matching_documents = []

        for document in ALL_DOCUMENTS:

            text = document.page_content or ""

            found_initial = extract_field_from_text(
                text,
                "minimum initial investment"
            )

            found_subsequent = extract_field_from_text(
                text,
                "minimum subsequent investment"
            )

            if (
                found_initial
                and found_subsequent
            ):

                initial_norm = normalize_text(
                    found_initial
                )

                subsequent_norm = normalize_text(
                    found_subsequent
                )

                if (
                    "500" in initial_norm
                    and "100" in subsequent_norm
                ):

                    matching_documents.append(
                        document
                    )

        # ----------------------------------------------------
        # Identify funds
        # ----------------------------------------------------

        funds = []

        for document in matching_documents:

            fund = identify_fund_from_document(
                document
            )

            if fund and fund not in funds:

                funds.append(
                    fund
                )

        # ----------------------------------------------------
        # If exact chunks don't contain fund name,
        # find nearest fund section.
        # ----------------------------------------------------

        if not funds:

            for document in matching_documents:

                chunk_id = get_chunk_id(
                    document
                )

                if chunk_id is None:

                    continue

                # Find closest known fund section

                best_fund = None

                best_distance = 999999

                for fund in FUND_NAMES:

                    starts = find_fund_start_chunks(
                        fund
                    )

                    for start in starts:

                        distance = abs(
                            chunk_id - start
                        )

                        if distance < best_distance:

                            best_distance = distance

                            best_fund = fund

                if (
                    best_fund
                    and best_distance <= SECTION_WINDOW
                ):

                    if best_fund not in funds:

                        funds.append(
                            best_fund
                        )

        if funds:

            print(
                "Matching funds:",
                funds
            )

            if len(funds) == 1:

                return (
                    f"{funds[0].title()} "
                    f"has a minimum initial "
                    f"investment of PKR 500/- "
                    f"and a minimum subsequent "
                    f"investment of PKR 100/-."
                )

            return (
                "The funds matching these "
                "investment requirements are:\n"
                + "\n".join(
                    f"- {fund.title()}"
                    for fund in funds
                )
            )

    # --------------------------------------------------------
    # Generic fund search
    # --------------------------------------------------------

    vector_results = vector_retrieval(
        query,
        None,
        field
    )

    funds = []

    for score, result in vector_results:

        fund = identify_fund_from_document(
            result
        )

        if fund and fund not in funds:

            funds.append(
                fund
            )

    if funds:

        return (
            "The matching fund(s) are:\n"
            + "\n".join(
                f"- {fund.title()}"
                for fund in funds
            )
        )

    return (
        "I could not find a matching fund "
        "in the document."
    )


# ============================================================
# 37. COMPARISON QUERY
# ============================================================

def answer_comparison(
    query,
    funds,
    field
):

    print(
        "\n========== FUND COMPARISON =========="
    )

    if len(funds) < 2:

        return None

    values = {}

    for fund in funds:

        print(
            f"\nRetrieving: {fund}"
        )

        results = retrieve_documents(
            query,
            fund,
            field
        )

        value = extract_direct_value(
            results,
            fund,
            field
        )

        # ----------------------------------------------------
        # If direct extraction failed, search entire section
        # ----------------------------------------------------

        if not value:

            section = get_fund_section(
                fund
            )

            section_results = [
                (
                    score_document(
                        document,
                        fund,
                        field
                    ),
                    document
                )
                for document in section
            ]

            section_results.sort(
                key=lambda x: x[0],
                reverse=True
            )

            value = extract_direct_value(
                section_results[
                    :MAX_LLM_RESULTS
                ],
                fund,
                field
            )

        values[fund] = value

    # --------------------------------------------------------
    # Management fee comparison
    # --------------------------------------------------------

    if field == "management fee":

        answer_lines = []

        for fund in funds:

            value = values.get(
                fund
            )

            if value:

                answer_lines.append(
                    f"{fund.title()}: {value}"
                )

            else:

                answer_lines.append(
                    f"{fund.title()}: "
                    "Not found"
                )

        # Difference if both numeric
        numeric_values = {}

        for fund, value in values.items():

            if value:

                match = re.search(
                    r"(\d+(?:\.\d+)?)\s*%",
                    value
                )

                if match:

                    numeric_values[fund] = float(
                        match.group(1)
                    )

        if len(numeric_values) == 2:

            items = list(
                numeric_values.items()
            )

            fund1, value1 = items[0]

            fund2, value2 = items[1]

            difference = abs(
                value1 - value2
            )

            answer_lines.append(
                f"\nDifference: "
                f"{difference:.2f} percentage points."
            )

        return "\n".join(
            answer_lines
        )

    # --------------------------------------------------------
    # General comparison
    # --------------------------------------------------------

    context_lines = []

    for fund, value in values.items():

        context_lines.append(
            f"{fund.title()}: "
            f"{value if value else 'Not found'}"
        )

    return (
        "\n".join(context_lines)
    )


# ============================================================
# 38. BUILD SMALL LLM CONTEXT
# ============================================================

def build_context(
    scored_results,
    max_results=MAX_LLM_RESULTS
):

    context_parts = []

    for score, result in scored_results[
        :max_results
    ]:

        metadata = result.metadata or {}

        context_parts.append(
            f"""
CHUNK ID: {metadata.get("chunk_id", "")}

MAIN HEADING:
{metadata.get("main_heading", "")}

SUB HEADING:
{metadata.get("sub_heading", "")}

CONTENT:
{result.page_content}
"""
        )

    context = (
        "\n\n"
        "=============================="
        "\n\n"
    ).join(
        context_parts
    )

    # --------------------------------------------------------
    # HARD CONTEXT LIMIT
    # --------------------------------------------------------

    if len(context) > MAX_CONTEXT_CHARS:

        context = context[
            :MAX_CONTEXT_CHARS
        ]

        context += (
            "\n\n[Context truncated]"
        )

    return context


# ============================================================
# 39. LLM ANSWER WITH FALLBACK
# ============================================================

def generate_llm_answer(
    query,
    detected_fund,
    detected_field,
    context
):

    if not context:

        return (
            "I could not find this information "
            "in the document."
        )

    prompt = f"""
You are an AI assistant answering questions about
Alfalah Fund Managers' Report July 2026.

USER QUESTION:
{query}

DETECTED FUND:
{detected_fund}

DETECTED FIELD:
{detected_field}

RULES:

1. Use ONLY the supplied document context.

2. Do NOT use outside knowledge.

3. Do NOT invent information.

4. If a fund is detected, answer ONLY about that fund.

5. Do not mix information from different funds.

6. Nearby chunks can belong to the same fund section
   because PDF extraction may split tables across chunks.

7. For tables, carefully identify the correct column.

8. If the requested information is present, answer it.

9. If the requested information is not present, say exactly:

I could not find this information in the document.

10. Keep the answer concise.

DOCUMENT CONTEXT:

{context}

ANSWER:
"""

    # ========================================================
    # PRIMARY LLM
    # ========================================================

    try:

        print(
            "\n========== PRIMARY LLM =========="
        )

        print(
            f"Using model: {PRIMARY_MODEL_NAME}"
        )

        response = primary_llm.invoke(
            prompt
        )

        answer = response.content.strip()

        print(
            "Primary LLM succeeded."
        )

        return answer

    # ========================================================
    # PRIMARY LLM FAILURE
    # ========================================================

    except Exception as primary_error:

        print(
            "\n========== PRIMARY LLM FAILED =========="
        )

        print(
            f"Primary model: {PRIMARY_MODEL_NAME}"
        )

        print(
            "Error:",
            primary_error
        )

        print(
            "\n========== ACTIVATING FALLBACK LLM =========="
        )

        print(
            f"Fallback model: {FALLBACK_MODEL_NAME}"
        )

        # ====================================================
        # FALLBACK LLM
        # ====================================================

        try:

            fallback_response = fallback_llm.invoke(
                prompt
            )

            fallback_answer = (
                fallback_response.content.strip()
            )

            print(
                "Fallback LLM succeeded."
            )

            return fallback_answer

        # ====================================================
        # BOTH MODELS FAILED
        # ====================================================

        except Exception as fallback_error:

            print(
                "\n========== FALLBACK LLM FAILED =========="
            )

            print(
                f"Fallback model: {FALLBACK_MODEL_NAME}"
            )

            print(
                "Error:",
                fallback_error
            )

            return (
                "I could not generate the answer "
                "because both language model requests "
                "failed."
            )


# ============================================================
# 40. MAIN ANSWER FUNCTION
# ============================================================

def answer_query(
    query
):

    detected_funds = detect_all_funds(
        query
    )

    detected_fund = (
        detected_funds[0]
        if detected_funds
        else None
    )

    detected_field = detect_field(
        query
    )

    query_type = detect_query_type(
        query
    )

    print(
        "\n========== QUERY ANALYSIS =========="
    )

    print(
        "Detected Funds:",
        detected_funds
        if detected_funds
        else "None"
    )

    print(
        "Detected Field:",
        detected_field
        if detected_field
        else "None"
    )

    print(
        "Query Type:",
        query_type
    )

    # ========================================================
    # FUND SEARCH
    # ========================================================

    if query_type == "fund_search":

        return answer_fund_search(
            query,
            detected_field
        )


    # ========================================================
    # COMPARISON
    # ========================================================

    if query_type == "comparison":

        comparison_answer = answer_comparison(
            query,
            detected_funds,
            detected_field
        )

        if comparison_answer:

            return comparison_answer


    # ========================================================
    # NORMAL QUESTION
    # ========================================================

    if not detected_fund:

        return (
            "I could not identify the fund in "
            "your question."
        )

    # --------------------------------------------------------
    # Retrieve
    # --------------------------------------------------------

    scored_results = retrieve_documents(
        query,
        detected_fund,
        detected_field
    )

    if not scored_results:

        return (
            "I could not find this information "
            "in the document."
        )

    # --------------------------------------------------------
    # Print retrieved chunks
    # --------------------------------------------------------

    print(
        "\n========== RETRIEVED CHUNKS =========="
    )

    for i, (
        score,
        result
    ) in enumerate(
        scored_results
    ):

        print(
            f"\n--- RESULT {i + 1} "
            f"(SCORE: {score}) ---"
        )

        print(
            "METADATA:"
        )

        print(
            result.metadata
        )

        print(
            "\nCONTENT:"
        )

        print(
            result.page_content
        )

    # --------------------------------------------------------
    # Direct extraction
    # --------------------------------------------------------

    direct_value = extract_direct_value(
        scored_results,
        detected_fund,
        detected_field
    )

    if direct_value:

        print(
            "\n========== DIRECT EXTRACTION =========="
        )

        print(
            "Extracted:",
            direct_value
        )

        # ----------------------------------------------------
        # Simple fields do NOT need LLM
        # ----------------------------------------------------

        if detected_field in [

            "management fee",

            "minimum initial investment",

            "minimum subsequent investment",

            "risk profile",

            "launch date",

            "sales load",

            "july return",

            "fytd",

            "365 days return",

            "3-year return",

            "5-year return"

        ]:

            return direct_value

    # --------------------------------------------------------
    # LLM
    # --------------------------------------------------------

    context = build_context(
        scored_results
    )

    print(
        "\n========== LLM CONTEXT INFO =========="
    )

    print(
        "Context characters:",
        len(context)
    )

    return generate_llm_answer(
        query,
        detected_fund,
        detected_field,
        context
    )


# ============================================================
# 41. START APPLICATION
# ============================================================

print(
    "\n======================================"
)

print(
    "ALFALAH FUND DOCUMENT AI READY"
)

print(
    f"Primary Groq Model: {PRIMARY_MODEL_NAME}"
)

print(
    f"Fallback Groq Model: {FALLBACK_MODEL_NAME}"
)

print(
    "Fallback activates automatically if "
    "the primary LLM request fails."
)

print(
    "Type 'exit' to quit."
)

print(
    "======================================"
)


# ============================================================
# 42. CHAT LOOP
# ============================================================

if __name__ == "__main__":

    while True:

        try:

            query = input(
                "\nYou: "
            ).strip()

        except KeyboardInterrupt:

            print(
                "\nGoodbye!"
            )

            break

        # ----------------------------------------------------
        # Exit
        # ----------------------------------------------------

        if query.lower() == "exit":

            print(
                "Goodbye!"
            )

            break

        if not query:

            continue

        # ----------------------------------------------------
        # Answer
        # ----------------------------------------------------

        answer = answer_query(
            query
        )

        print(
            "\n========== AI ANSWER =========="
        )

        print(
            answer
        )