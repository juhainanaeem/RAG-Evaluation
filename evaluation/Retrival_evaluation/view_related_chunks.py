import json
import os
import sys


FROZEN_CHUNKS_PATH = "documents/frozen_chunks.json"


def load_chunks():
    if not os.path.exists(FROZEN_CHUNKS_PATH):
        print(f"ERROR: {FROZEN_CHUNKS_PATH} nahi mili.")
        exit()
    with open(FROZEN_CHUNKS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def print_chunk(chunk):
    meta = chunk["metadata"]
    print("\n" + "-" * 80)
    print(f"chunk_id     : {meta.get('chunk_id')}")
    print(f"main_heading : {meta.get('main_heading')}")
    print(f"sub_heading  : {meta.get('sub_heading')}")
    print("content:")
    print(chunk["page_content"])


def main():

    if len(sys.argv) < 2:
        print("Usage: python view_related_chunks.py <chunk_id> [--same-section]")
        exit()

    target_id = int(sys.argv[1])
    same_section_only = "--same-section" in sys.argv

    chunks = load_chunks()
    by_id = {c["metadata"].get("chunk_id"): c for c in chunks}

    target_chunk = by_id.get(target_id)
    if not target_chunk:
        print(f"chunk_id {target_id} nahi mili.")
        exit()

    target_fund = target_chunk["metadata"].get("main_heading", "")
    target_section = target_chunk["metadata"].get("sub_heading", "")

    print(f"\nTarget chunk_id {target_id}")
    print(f"Fund (main_heading)    : {target_fund}")
    print(f"Section (sub_heading)  : {target_section}")

    if same_section_only:
        print(f"\nDhoondh raha hoon SAME FUND + SAME SECTION wale chunks...\n")
    else:
        print(f"\nDhoondh raha hoon SAME FUND ke SAB chunks (poora fund section)...\n")

    related = []

    for chunk in chunks:
        meta = chunk["metadata"]
        fund = meta.get("main_heading", "")

        if fund != target_fund:
            continue

        if same_section_only:
            section = meta.get("sub_heading", "")
            if section != target_section:
                continue

        related.append(chunk)

    # sort by chunk_id so they read in original order
    related.sort(key=lambda c: c["metadata"].get("chunk_id", 0))

    print(f"Total related chunks found: {len(related)}\n")
    print("=" * 80)
    print("COMBINED CONTENT (sab chunks ek sath, order mein):")
    print("=" * 80)

    for chunk in related:
        cid = chunk["metadata"].get("chunk_id")
        marker = "  <-- YEH TARGET CHUNK THA" if cid == target_id else ""
        print(f"\n>>> chunk_id {cid}{marker}")
        print_chunk(chunk)

    print("\n" + "=" * 80)
    print(f"DONE. {len(related)} chunks dikhaye (chunk_ids: "
          f"{[c['metadata'].get('chunk_id') for c in related]})")


if __name__ == "__main__":
    main()