import os
import re
import json
import hashlib
import unicodedata
from pathlib import Path

# ===============================
# CONFIG
# ===============================

INPUT_FOLDER = "Openlibrary_texts"          # folder with downloaded .txt files
OUTPUT_FILE = "open_library_dataset.jsonl"
BLOCK_SIZE = 300                # words per block
MIN_WORDS = 250                 # filter threshold


# ===============================
# FRONT MATTER REMOVAL
# ===============================

def remove_front_matter(text):
    patterns = [
        r"\bCHAPTER\s+1\b",
        r"\bChapter\s+1\b",
        r"\bChapter\s+One\b",
        r"\bPROLOGUE\b",
        r"\bPrologue\b",
        r"\bINTRODUCTION\b",
        r"\bIntroduction\b",
    ]

    matches = []

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            matches.append(match.start())

    if matches:
        return text[min(matches):]

    return text


# ===============================
# BACK MATTER REMOVAL
# ===============================

def remove_back_matter(text):
    patterns = [
        r"\bAcknowledg(e)?ments\b",
        r"\bABOUT THE AUTHOR\b",
        r"\bAbout the Author\b",
        r"\bBibliography\b",
        r"\bReferences\b",
        r"\bIndex\b",
        r"\bINTERNET ARCHIVE\b",
        r"Borrow this book",
        r"Limited preview",
    ]

    matches = []

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            matches.append(match.start())

    if matches:
        return text[:min(matches)]

    return text


# ===============================
# CLEANING
# ===============================

def clean_text(text):
    text = unicodedata.normalize("NFKC", text)

    # Remove page numbers
    text = re.sub(r"\n\d+\n", "\n", text)

    # Remove excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


# ===============================
# BLOCK SPLITTING
# ===============================

def split_into_blocks(text, block_size=300):
    words = text.split()
    blocks = []

    for i in range(0, len(words), block_size):
        chunk = words[i:i+block_size]
        if len(chunk) >= block_size:
            blocks.append(" ".join(chunk))

    return blocks


# ===============================
# BLOCK QUALITY FILTER
# ===============================

def is_valid_block(text):
    words = text.split()

    if len(words) < MIN_WORDS:
        return False

    digit_ratio = sum(c.isdigit() for c in text) / max(len(text), 1)
    if digit_ratio > 0.05:
        return False

    uppercase_ratio = sum(c.isupper() for c in text) / max(len(text), 1)
    if uppercase_ratio > 0.3:
        return False

    if text.count(".") < 3:
        return False

    return True


# ===============================
# DEDUPLICATION
# ===============================

def deduplicate_blocks(blocks):
    seen = set()
    unique = []

    for block in blocks:
        h = hashlib.md5(block.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(block)

    return unique


# ===============================
# PROCESS SINGLE BOOK
# ===============================

def process_book(path):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

        text = remove_front_matter(text)
        text = remove_back_matter(text)
        text = clean_text(text)

        blocks = split_into_blocks(text, BLOCK_SIZE)
        blocks = [b for b in blocks if is_valid_block(b)]

        return blocks

    except Exception as e:
        print(f"Error processing {path}: {e}")
        return []


# ===============================
# MAIN
# ===============================

def main():
    input_path = Path(INPUT_FOLDER)
    all_blocks = []

    print("Processing books...\n")

    for file in input_path.glob("*.txt"):
        print(f"Processing: {file.name}")
        blocks = process_book(file)
        all_blocks.extend(blocks)

    print("\nDeduplicating...")
    all_blocks = deduplicate_blocks(all_blocks)

    print(f"Total blocks: {len(all_blocks)}")

    print("Saving dataset...")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for block in all_blocks:
            entry = {
                "label": "human",
                "text": block
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print("Done.")


if __name__ == "__main__":
    main()