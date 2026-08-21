import os
from dotenv import load_dotenv
from llama_parse import LlamaParse

# Load .env
load_dotenv()

api_key = os.getenv("LLAMA_CLOUD_API_KEY")

if not api_key:
    print("ERROR: LLAMA_CLOUD_API_KEY not found in .env")
    exit()

# Create parser
parser = LlamaParse(  
    api_key=api_key,
    result_type="markdown", 
    prompt="Please extract the text from the PDF and convert it to Markdown format. Preserve headings, lists, and other formatting as much as possible."
)                                 

print("Starting LlamaParse...")

# Parse PDF
documents = parser.load_data(
    "documents/Islamic-FMR-Final.pdf"
)

print("PDF parsed successfully!")
print("Number of parsed documents:", len(documents))

# Save result as Markdown
output_file = "documents/Islamic-FMR-Final_LLAMAPARSE.md"

with open(output_file, "w", encoding="utf-8") as f:

    for document in documents:
        f.write(document.text)
        f.write("\n\n")

print("Markdown saved to:")
print(output_file)