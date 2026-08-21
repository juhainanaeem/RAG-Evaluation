import os
import re

from dotenv import load_dotenv
from llama_parse import LlamaParse

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

LLAMA_CLOUD_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY")

if not LLAMA_CLOUD_API_KEY:
    print("ERROR: LLAMA_CLOUD_API_KEY not found in .env")
    exit()


# ============================================================
# 2. FILE PATHS
# ============================================================

PDF_PATH = "documents/Islamic-FMR-Final.pdf"

ORIGINAL_MD_PATH = "documents/Islamic-FMR-Final.md"

STRUCTURED_MD_PATH = "documents/Islamic-FMR-structured.md"

CHROMA_PATH = "./chroma_db_llamaparse"


# ============================================================
# 3. INITIALIZE LLAMAPARSE
# ============================================================

print("\n===================================")
print("INITIALIZING LLAMAPARSE")
print("===================================")

parser = LlamaParse(
    api_key=LLAMA_CLOUD_API_KEY,
    result_type="markdown",
    verbose=True
)


# ============================================================
# 4. LOAD PDF
# ============================================================

print("\nParsing PDF with LlamaParse...")

documents = parser.load_data(PDF_PATH)

print("\nPDF parsed successfully!")

print(
    "Number of parsed pages:",
    len(documents)
)


# ============================================================
# 5. COMBINE ALL MARKDOWN
# ============================================================

full_markdown = "\n\n".join(
    doc.text
    for doc in documents
)

print(
    "\nTotal markdown characters:",
    len(full_markdown)
)


# ============================================================
# 6. SAVE ORIGINAL MARKDOWN
# ============================================================

os.makedirs(
    "documents",
    exist_ok=True
)

with open(
    ORIGINAL_MD_PATH,
    "w",
    encoding="utf-8"
) as f:

    f.write(full_markdown)

print(
    "\nOriginal Markdown saved:",
    ORIGINAL_MD_PATH
)


# ============================================================
# 7. CLEAN REPEATED PDF HEADER / FOOTER
# ============================================================

def clean_text(text):

    # Convert HTML entity
    text = text.replace(
        "&#x26;",
        "&"
    )

    # Remove phone number
    text = re.sub(
        r"021-111-090-090",
        "",
        text
    )

    # Remove markdown website
    text = re.sub(
        r"\[www\.alfalahamc\.com\]\(http://www\.alfalahamc\.com\)",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Remove plain website
    text = re.sub(
        r"www\.alfalahamc\.com",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Remove WealthUnlocked
    text = re.sub(
        r"#WealthUnlocked",
        "",
        text,
        flags=re.IGNORECASE
    )

    return text


full_markdown = clean_text(
    full_markdown
)


# ============================================================
# 8. NORMALIZE HEADING TEXT
# ============================================================

def normalize_heading(text):

    text = text.strip()

    # Remove markdown formatting
    text = re.sub(
        r"[*_`]",
        "",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# 9. SECTION HEADINGS
# ============================================================

SECTION_HEADINGS = {

    "FUND INFORMATION",

    "FUND DETAILS",

    "INVESTMENT OBJECTIVE",

    "ASSET ALLOCATION",

    "INVESTMENT COMMITTEE",

    "FUND PERFORMANCE",

    "PERFORMANCE",

    "PORTFOLIO",

    "RISK PROFILE",

    "INVESTMENT STRATEGY",

    "FUND MANAGER'S REPORT",

    "FUND MANAGERS' REPORT",

    "FUND MANAGERS’ REPORT",

    "FUND MANAGER REPORT",

    "INVESTMENT COMMITTEE",

    "RISK AND RETURN PROFILE",

    "TOP TEN HOLDINGS",

    "ASSET ALLOCATION (% OF TOTAL ASSETS)",

    "PERFORMANCE SUMMARY",

    "EXPENSE RATIO",

    "DISTRIBUTION",

    "DISCLAIMER"
}


# ============================================================
# 10. GENERIC HEADINGS
# ============================================================

GENERIC_HEADINGS = {

    "ISLAMIC FUND MANAGERS REPORT",

    "SHARIAH FUND MANAGERS REPORT",

    "RISK PROFILE OF SHARIAH COLLECTIVE INVESTMENT SCHEMES/PLANS",

    "FUND INFORMATION",

    "FUND DETAILS",

    "INVESTMENT OBJECTIVE",

    "ASSET ALLOCATION",

    "INVESTMENT COMMITTEE",

    "FUND PERFORMANCE",

    "PERFORMANCE",

    "PORTFOLIO",

    "RISK PROFILE",

    "INVESTMENT STRATEGY",

    "DISCLAIMER",

    "ELEVATED"
}


# ============================================================
# 11. FUND NAME DETECTION
# ============================================================

def is_fund_name(text):

    text = normalize_heading(text)

    if not text:
        return False

    upper_text = text.upper()

    # Generic headings are NOT fund names
    if upper_text in GENERIC_HEADINGS:
        return False

    # Ignore headings that are obviously sections
    if upper_text in SECTION_HEADINGS:
        return False

    # --------------------------------------------------------
    # Known Alfalah fund naming patterns
    # --------------------------------------------------------

    patterns = [

        r"^Alfalah Islamic .*Fund.*$",

        r"^Alfalah GHP Islamic .*Fund.*$",

        r"^Alfalah .* Islamic .*Fund.*$",

        r"^Alfalah Balochistan Islamic Pension Fund.*$",

        r"^Alfalah GOPB Islamic Pension Fund.*$",

        r"^Alfalah Islamic Sovereign.*$",

        r"^Alfalah Islamic Stable Return Fund.*$",

        r"^Alfalah Islamic Amdani Fund.*$",

        r"^Alfalah .* Pension Fund.*$"
    ]

    for pattern in patterns:

        if re.match(
            pattern,
            text,
            re.IGNORECASE
        ):

            return True

    return False


# ============================================================
# 12. SPECIAL SPLIT FUND NAMES
# ============================================================

def detect_split_fund_name(
    lines,
    index
):

    """
    Detect fund names that LlamaParse has split
    across multiple # headings.

    Example:

    # Alfalah Islamic
    # Money Market Fund

    becomes:

    Alfalah Islamic Money Market Fund
    """

    if index >= len(lines):
        return None, 0

    first = normalize_heading(
        lines[index]
    )

    if first.lower() != "alfalah islamic":
        return None, 0

    # Check next heading
    if index + 1 < len(lines):

        second_line = lines[index + 1].strip()

        second_match = re.match(
            r"^#{1,6}\s+(.+)$",
            second_line
        )

        if second_match:

            second = normalize_heading(
                second_match.group(1)
            )

            if second.lower() == "money market fund":

                return (
                    "Alfalah Islamic Money Market Fund",
                    2
                )

    return None, 0


# ============================================================
# 13. BUILD HIERARCHICAL DOCUMENTS
# ============================================================

print("\n===================================")
print("BUILDING HIERARCHICAL STRUCTURE")
print("===================================")

lines = full_markdown.splitlines()

structured_chunks = []

current_fund = None

current_section = None

current_content = []


# ============================================================
# SAVE CURRENT CHUNK
# ============================================================

def save_current_chunk():

    global current_content

    content = "\n".join(
        current_content
    ).strip()

    if not content:
        current_content = []
        return

    metadata = {

        "source":
            "Islamic-FMR-Final.pdf",

        "main_heading":
            current_fund or "",

        "sub_heading":
            current_section or ""
    }

    structured_chunks.append(

        Document(

            page_content=content,

            metadata=metadata
        )
    )

    current_content = []


# ============================================================
# PARSE LINE BY LINE
# ============================================================

i = 0

while i < len(lines):

    line = lines[i]

    stripped = line.strip()


    # --------------------------------------------------------
    # EMPTY LINE
    # --------------------------------------------------------

    if not stripped:

        current_content.append(line)

        i += 1

        continue


    # --------------------------------------------------------
    # CHECK MARKDOWN HEADING
    # --------------------------------------------------------

    heading_match = re.match(
        r"^#{1,6}\s+(.+)$",
        stripped
    )


    if heading_match:

        heading_text = normalize_heading(
            heading_match.group(1)
        )


        # ====================================================
        # SPECIAL CASE:
        #
        # # Alfalah Islamic
        # # Money Market Fund
        #
        # ->
        #
        # Alfalah Islamic Money Market Fund
        # ====================================================

        split_fund, lines_used = (
            detect_split_fund_name(
                lines,
                i
            )
        )


        if split_fund:

            save_current_chunk()

            current_fund = split_fund

            current_section = None

            current_content = [

                f"# {current_fund}"

            ]

            i += lines_used

            continue


        # ====================================================
        # NORMAL FUND NAME
        # ====================================================

        if is_fund_name(
            heading_text
        ):

            save_current_chunk()

            current_fund = heading_text

            current_section = None

            current_content = [

                f"# {current_fund}"

            ]

            i += 1

            continue


        # ====================================================
        # SECTION HEADING
        # ====================================================

        if (
            heading_text.upper()
            in SECTION_HEADINGS
        ):

            if current_fund:

                save_current_chunk()

                current_section = (
                    heading_text
                )

                current_content = [

                    f"## {current_section}"

                ]

                i += 1

                continue


        # ====================================================
        # GENERIC HEADING
        # ====================================================

        if (
            heading_text.upper()
            in GENERIC_HEADINGS
        ):

            # Do not treat generic report headings
            # as fund names.

            current_content.append(
                line
            )

            i += 1

            continue


        # ====================================================
        # OTHER HEADING
        # ====================================================

        current_content.append(
            line
        )

        i += 1

        continue


    # ========================================================
    # NORMAL CONTENT
    # ========================================================

    current_content.append(
        line
    )

    i += 1


# ============================================================
# SAVE LAST CHUNK
# ============================================================

save_current_chunk()


print(
    "\nInitial hierarchical chunks:",
    len(structured_chunks)
)


# ============================================================
# 14. SPLIT ONLY VERY LARGE SECTIONS
# ============================================================

print(
    "\nChecking for very large sections..."
)


splitter = RecursiveCharacterTextSplitter(

    chunk_size=3500,

    chunk_overlap=400,

    separators=[
        "\n\n",
        "\n",
        " ",
        ""
    ]
)


final_chunks = []


for document in structured_chunks:

    if len(
        document.page_content
    ) <= 3500:

        final_chunks.append(
            document
        )

    else:

        smaller_chunks = (
            splitter.split_documents(
                [document]
            )
        )

        # Preserve hierarchy metadata
        for small_chunk in smaller_chunks:

            small_chunk.metadata[
                "main_heading"
            ] = document.metadata.get(
                "main_heading",
                ""
            )

            small_chunk.metadata[
                "sub_heading"
            ] = document.metadata.get(
                "sub_heading",
                ""
            )

            small_chunk.metadata[
                "source"
            ] = document.metadata.get(
                "source",
                "Islamic-FMR-Final.pdf"
            )

            final_chunks.append(
                small_chunk
            )


chunks = final_chunks


# ============================================================
# 15. ADD CHUNK IDs
# ============================================================

for i, chunk in enumerate(chunks):

    chunk.metadata[
        "chunk_id"
    ] = i


# ============================================================
# 16. SAVE STRUCTURED MARKDOWN
# ============================================================

structured_markdown = "\n\n".join(

    chunk.page_content

    for chunk in chunks
)


with open(

    STRUCTURED_MD_PATH,

    "w",

    encoding="utf-8"

) as f:

    f.write(
        structured_markdown
    )


print(
    "\nStructured Markdown saved:"
)

print(
    STRUCTURED_MD_PATH
)


# ============================================================
# 17. PRINT GENERAL SAMPLE
# ============================================================

print("\n===================================")
print("SAMPLE HIERARCHICAL CHUNKS")
print("===================================")


for chunk in chunks[:10]:

    print(
        "\n-----------------------------------"
    )

    print(
        "CHUNK ID:",
        chunk.metadata.get(
            "chunk_id"
        )
    )

    print(
        "MAIN HEADING:",
        chunk.metadata.get(
            "main_heading"
        )
    )

    print(
        "SUB HEADING:",
        chunk.metadata.get(
            "sub_heading"
        )
    )

    print(
        "\nCONTENT:"
    )

    print(
        chunk.page_content[:1000]
    )


# ============================================================
# 18. SPECIFIC MONEY MARKET FUND CHECK
# ============================================================

print("\n===================================")
print("MONEY MARKET FUND CHECK")
print("===================================")


money_market_found = False


for chunk in chunks:

    main_heading = (
        chunk.metadata.get(
            "main_heading",
            ""
        )
    )

    if (
        "Alfalah Islamic Money Market Fund"
        in main_heading
    ):

        money_market_found = True

        print(
            "\n-----------------------------------"
        )

        print(
            "CHUNK ID:",
            chunk.metadata.get(
                "chunk_id"
            )
        )

        print(
            "MAIN HEADING:",
            main_heading
        )

        print(
            "SUB HEADING:",
            chunk.metadata.get(
                "sub_heading"
            )
        )

        print(
            "\nCONTENT:"
        )

        print(
            chunk.page_content[:2500]
        )


if not money_market_found:

    print(
        "\nWARNING:"
    )

    print(
        "Alfalah Islamic Money Market Fund "
        "was NOT detected."
    )


# ============================================================
# 19. LOAD EMBEDDING MODEL
# ============================================================

print("\n===================================")
print("LOADING EMBEDDING MODEL")
print("===================================")


embeddings = HuggingFaceEmbeddings(

    model_name=
    "sentence-transformers/all-MiniLM-L6-v2"
)


print(
    "Embedding model loaded!"
)


# ============================================================
# 20. CREATE CHROMA DATABASE
# ============================================================

print("\n===================================")
print("CREATING CHROMA DATABASE")
print("===================================")


vector_store = Chroma.from_documents(

    documents=chunks,

    embedding=embeddings,

    persist_directory=CHROMA_PATH
)


# ============================================================
# 21. SUCCESS
# ============================================================

print("\n===================================")

print(
    "DATABASE CREATED SUCCESSFULLY!"
)

print(
    "Total chunks:",
    len(chunks)
)

print(
    "Chroma location:",
    CHROMA_PATH
)

print("===================================")