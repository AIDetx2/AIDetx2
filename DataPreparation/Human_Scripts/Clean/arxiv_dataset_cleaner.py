import json
import re
from langdetect import detect, LangDetectException
from tqdm import tqdm

# --- CONFIG ---
INPUT_FILE = "Human_Scripts/datasets/arxiv_dataset.jsonl"
OUTPUT_FILE = "arxiv_dataset_clean.jsonl"
MIN_CHARS = 500        # discard entries shorter than this before splitting
BLOCK_SIZE = 10000     # split long texts into blocks of this size
MIN_BLOCK_SIZE = 500   # discard remainder blocks shorter than this
# --------------

def clean_text(text):
    """Remove excessive whitespace."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def is_english(text):
    try:
        return detect(text[:1000]) == "en"  # only check first 1000 chars for speed
    except LangDetectException:
        return False

def split_into_blocks(text, block_size, min_block_size):
    blocks = []
    while len(text) >= block_size:
        blocks.append(text[:block_size])
        text = text[block_size:]
    if len(text) >= min_block_size:
        blocks.append(text)
    return blocks

# --- Stats ---
total = 0
skipped_size = 0
skipped_lang = 0
written = 0

with open(INPUT_FILE, "r", encoding="utf-8") as in_f, \
     open(OUTPUT_FILE, "w", encoding="utf-8") as out_f:

    for line in tqdm(in_f, desc="Processing"):
        line = line.strip()
        if not line:
            continue
        total += 1

        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue

        text = record.get("text", "")
        label = record.get("label", "human")

        # 1. Clean
        text = clean_text(text)

        # 2. Min size filter
        if len(text) < MIN_CHARS:
            skipped_size += 1
            continue

        # 3. Language filter
        if not is_english(text):
            skipped_lang += 1
            continue

        # 4. Split into blocks
        blocks = split_into_blocks(text, BLOCK_SIZE, MIN_BLOCK_SIZE)
        for block in blocks:
            out_f.write(json.dumps({"label": label, "text": block}, ensure_ascii=False) + "\n")
            written += 1

print(f"\n--- Done ---")
print(f"Total entries read:       {total}")
print(f"Skipped (too short):      {skipped_size}")
print(f"Skipped (not English):    {skipped_lang}")
print(f"Blocks written:           {written}")