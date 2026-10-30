import os
import re
import shutil

INPUT_DIR = "books1618"
OUTPUT_DIR = "human_text_1000"

MAX_WORDS = 1000

def trim_to_words(text, max_words):
    """
    Keep only the first `max_words` words.
    Whitespace is normalized only for determining the word count.
    """
    words = re.findall(r"\S+", text)

    if len(words) <= max_words:
        return text

    return " ".join(words[:max_words])

def process_folder(input_dir, output_dir):
    processed = 0
    skipped = 0

    for root, dirs, files in os.walk(input_dir):

        relative_dir = os.path.relpath(root, input_dir)
        output_root = (
            output_dir
            if relative_dir == "."
            else os.path.join(output_dir, relative_dir)
        )

        os.makedirs(output_root, exist_ok=True)

        for filename in sorted(files):

            if not filename.lower().endswith(".txt"):
                continue

            input_path = os.path.join(root, filename)
            output_path = os.path.join(output_root, filename)

            try:
                with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()

                if not text.strip():
                    print(f"[SKIP] Empty: {input_path}")
                    skipped += 1
                    continue

                words = re.findall(r"\S+", text)

                if len(words) <= MAX_WORDS:
                    trimmed_text = text
                else:
                    trimmed_text = " ".join(words[:MAX_WORDS])

                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(trimmed_text)

                print(
                    f"[OK] {input_path} "
                    f"({len(words)} words -> "
                    f"{min(len(words), MAX_WORDS)} words)"
                )

                processed += 1

            except Exception as e:
                print(f"[ERROR] {input_path}: {e}")
                skipped += 1

    print("\n========================================")
    print("Finished")
    print("========================================")
    print(f"Processed: {processed}")
    print(f"Skipped:   {skipped}")
    print(f"Output:    {output_dir}")

if __name__ == "__main__":

    if not os.path.isdir(INPUT_DIR):
        raise SystemExit(
            f"Input directory not found: {INPUT_DIR}"
        )

    process_folder(INPUT_DIR, OUTPUT_DIR)