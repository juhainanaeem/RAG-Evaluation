import pymupdf4llm

pdf_path = "documents/Islamic-FMR-Final.pdf"
md_path = "documents/Islamic-FMR-Final.md"

print("Converting PDF to Markdown...")

markdown = pymupdf4llm.to_markdown(pdf_path)

with open(md_path, "w", encoding="utf-8") as f:
    f.write(markdown)

print("PDF converted successfully!")
print("Saved to:", md_path) 