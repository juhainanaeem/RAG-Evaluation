import os
import shutil

from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================
# 1. FILE PATH
# ============================================================

md_path = "documents/Islamic-FMR-Final.md"

if not os.path.exists(md_path):
    print("Markdown file not found!")
    print("Run: python pdf_to_md.py")
    exit()


# ============================================================
# 2. READ MARKDOWN
# ============================================================

print("Loading Markdown file...")

with open(md_path, "r", encoding="utf-8") as f:
    markdown_text = f.read()


# ============================================================
# 3. H2 / H3 CHUNKING
# ============================================================

headers_to_split_on = [
    ("#", "H1"),
    ("##", "H2"),
    ("###", "H3"),
]

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False
)

documents = splitter.split_text(markdown_text)

print("Number of sections:", len(documents))


# ============================================================
# 4. SECONDARY RECURSIVE CHUNKING
# ============================================================

# If an H2 section is very large, split it further.

from langchain_text_splitters import RecursiveCharacterTextSplitter

recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=200,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]
)

chunks = recursive_splitter.split_documents(documents)

print("Number of final chunks:", len(chunks))


# ============================================================
# 5. ADD CHUNK IDs
# ============================================================

for i, chunk in enumerate(chunks):

    chunk.metadata["chunk_id"] = i


# ============================================================
# 6. PRINT CHUNKS
# ============================================================

print("\n==========================================")
print("CHECKING CHUNKS")
print("==========================================")

for i, chunk in enumerate(chunks):

    print(f"\n--- CHUNK {i + 1} ---")

    print("METADATA:")
    print(chunk.metadata)

    print("\nCONTENT:")
    print(chunk.page_content)

    print("------------------------------------------")


# ============================================================
# 7. CREATE EMBEDDINGS
# ============================================================

print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# 8. DELETE OLD DATABASE
# ============================================================

database_path = "./chroma_db_h2"

if os.path.exists(database_path):

    print("\nDeleting old Chroma database...")

    shutil.rmtree(database_path)


# ============================================================
# 9. CREATE CHROMA DATABASE
# ============================================================

print("\nCreating Chroma database...")

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=database_path
)


# ============================================================
# 10. TEST RETRIEVAL
# ============================================================

print("\n==========================================")
print("TESTING RETRIEVAL")
print("==========================================")

test_query = "group members"

results = vector_store.similarity_search(
    test_query,
    k=5
)

for i, result in enumerate(results):

    print(f"\n--- RESULT {i + 1} ---")

    print("METADATA:")
    print(result.metadata)

    print("\nCONTENT:")
    print(result.page_content)


# ============================================================
# 11. DONE
# ============================================================

print("\n==========================================")
print("DATABASE CREATED SUCCESSFULLY!")
print("==========================================")

print("Total chunks:", len(chunks))