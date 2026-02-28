import csv
import html
import json
import os
import re
import unicodedata
import re
from unidecode import unidecode


def bbc_news(input_csv, output_jsonl):
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)

    with open(input_csv, "r", encoding="utf-8") as csvfile, open(output_jsonl, "a", encoding="utf-8") as jsonlfile:
        reader = csv.DictReader(csvfile,delimiter="\t")
        for i, row in enumerate(reader):
            text = row.get("content", "").strip()
            if not text:
                continue

            entry = {
                "label": "human",
                "text": text
            }

            jsonlfile.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Exported to {output_jsonl}")

def clean_text(text: str) -> str:
    #print("text",text)
    # PRIMEIRO: Substituir quebras de linha por espaços
    text = text.replace('\\n"', '"')  # This handles \" in source
    text = text.replace('\n', ' ')
    text = text.replace('\r', ' ')
    
    # Normalize Unicode
    text = unicodedata.normalize("NFKC", text)

    # Usa unidecode para transliterar automaticamente
    # α → a, β → b, λ → l, etc.
    text = unidecode(text)  # Descomenta se quiseres tudo em ASCII
    # Remove control chars
    text = re.sub(r"[\x00-\x08\x0B-\x0C\x0E-\x1F\x7F]", "", text)

    # Remove HTML tags (including content inside)
    text = re.sub(r'<[^>]+>', '', text)

    text = re.sub(r'<\w+\s*$', '', text)

    text = re.sub(r'\(Source:\s*[^)]*\)', '', text, flags=re.IGNORECASE)

    # Remove various timestamp/datestamp patterns
    # Remove timestamp patterns with optional trailing words like "Report:"
    # Matches: "Updated: ... 2015 | Posted: ... 2015 Report:"
    text = re.sub(
        r'(Updated|Posted|Published|Modified|Last\s+Updated):\s*[^\|]*?\d{4}(\s*\|\s*(Updated|Posted|Published|Modified|Last\s+Updated):\s*[^\|]*?\d{4})*\s*(\w+:)?',
        '',
        text,
        flags=re.IGNORECASE
    )
    
    # Remove remaining pipes and colons at the start
    text = re.sub(r'^\s*[\|\:]+\s*', '', text)

    text = re.sub(r'^\s*>\s*Top\s+News\s*', '', text, flags=re.IGNORECASE)
    
    # Fix hyphen breaks
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    
    # Comprimir espaços múltiplos
    text = re.sub(r" {2,}", " ", text)
    
    text = text.strip()
    return text

""" def is_valid_text(text: str) -> bool:
    #Check if text should be included in the dataset
    
    # Reject if contains form/template placeholders
    invalid_patterns = [
        r'\{\*\s*#',  # Matches {* #...
        r'\*\}',      # Matches *}
        r'registration.*Blank',  # Form field patterns
        r'emailAddress.*Blank',
        r'#registrationForm',  # Registration form markers
        r'traditionalRegistration',  # Form field patterns
        r'Sign\s+In\s+\{\*',  # Sign in forms
    ]
    
    for pattern in invalid_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return False
    
    return True """

def is_valid_text(text: str) -> bool:
    """Check if text should be included in the dataset"""
    
    # Reject if contains form/template placeholders
    invalid_patterns = [
        r'\{\*\s*#',  # Matches {* #...
        r'\*\}',      # Matches *}
        r'registration.*Blank',  # Form field patterns
        r'emailAddress.*Blank',
        r'#registrationForm',  # Registration form markers
        r'traditionalRegistration',  # Form field patterns
        r'Sign\s+In\s+\{\*',  # Sign in forms
    ]
    
    for pattern in invalid_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return False
    
    # Reject encoded/corrupted text patterns
    # Common ROT47/entity-encoded patterns: kAm, k^Am, E96, etc.
    encoded_patterns = [
        r'kAm',           # Very common in your examples
        r'k\^Am',         # Also common
        r'E96\s+[a-z0-9@\$]{3,}',  # "E96" followed by encoded chars
        r'[0-9]{2,}\\\\',  # Numbers with double backslash
        r'@7\s+\$',       # Common encoded word patterns
        r':?56A6?56?E',   # Encoded "independent"
        r'AC@D64FE@C',    # Encoded "prosecutor"
    ]
    
    for pattern in encoded_patterns:
        if re.search(pattern, text):
            return False
    
    # Reject if high density of backslash-number combinations
    if re.search(r'(\\[0-9]){3,}', text):
        return False
    
    # Reject if contains many consecutive lowercase letters mixed with numbers/symbols
    # Pattern like: "2?5 E9C66\\E6C>"
    if re.search(r'[a-z]{2,}[0-9@\$\\]{2,}[a-z]{2,}', text):
        return False
    
    return True

""" def other_news(input_dir, output_jsonl, min_words=100):
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    count_total = 0
    count_added = 0
    count_rejected = 0
    count_duplicates = 0

    for root, _, files in os.walk(input_dir):
        for file in files:
            if not file.endswith(".json"):
                continue

            file_path = os.path.join(root, file)
            count_total += 1
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                text = data.get("text", "")
                if not text:
                    continue

                if not is_valid_text(text):
                    count_rejected += 1
                    continue

                text = clean_text(text)
                word_count = len(text.split())

                if not is_valid_text(text):
                    count_rejected += 1
                    continue

                if word_count < min_words:
                    continue

                entry = {
                    "label": "human",
                    "text": text
                }

                with open(output_jsonl, "a", encoding="utf-8") as out:
                    out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    count_added += 1

            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                print(f"Skipped {file_path}: {e}")

    print(f"Processed {count_total} files, added {count_added}, rejected {count_rejected} (≥{min_words} words, cleaned) to {output_jsonl}") """

def other_news(input_dir, output_jsonl, min_words=100):
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    count_total = 0
    count_added = 0
    count_rejected = 0
    count_duplicates = 0
    
    # Load existing texts to check for duplicates
    existing_texts = set()
    if os.path.exists(output_jsonl):
        with open(output_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    existing_texts.add(entry.get("text", ""))
                except json.JSONDecodeError:
                    continue

    for root, _, files in os.walk(input_dir):
        for file in files:
            if not file.endswith(".json"):
                continue

            file_path = os.path.join(root, file)
            count_total += 1
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                text = data.get("text", "")
                if not text:
                    continue

                if not is_valid_text(text):
                    count_rejected += 1
                    continue

                # Decode HTML entities first
                text = html.unescape(text)
                text = clean_text(text)
                word_count = len(text.split())

                if not is_valid_text(text):
                    count_rejected += 1
                    continue

                if word_count < min_words:
                    continue

                # Check for duplicates
                if text in existing_texts:
                    count_duplicates += 1
                    continue

                entry = {
                    "label": "human",
                    "text": text
                }

                with open(output_jsonl, "a", encoding="utf-8") as out:
                    out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    existing_texts.add(text)
                    count_added += 1

            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                print(f"Skipped {file_path}: {e}")

    print(f"Processed {count_total} files, added {count_added}, rejected {count_rejected}, duplicates {count_duplicates} (≥{min_words} words) to {output_jsonl}")



def main():
    bbc_news("data/bbc-news-data.csv", "datasets/human/final/human_data_bbc.jsonl")
    other_news("data/political_news_articles/news","datasets/human/final/human_data_final.jsonl")
    other_news("data/finance/news1","datasets/human/final/human_data_final.jsonl")
    other_news("data/finance/news2","datasets/human/final/human_data_final.jsonl")
    other_news("data/finance/news3","datasets/human/final/human_data_final.jsonl")
    other_news("data/finance/news4","datasets/human/final/human_data_final.jsonl")
    other_news("data/sports/news","datasets/human/final/human_data_final.jsonl")
    other_news("data/technology/news1","datasets/human/final/human_data_final.jsonl")
    other_news("data/technology/news2","datasets/human/final/human_data_final.jsonl")
    other_news("data/travel/news1","datasets/human/final/human_data_final.jsonl")
    other_news("data/travel/news2","datasets/human/final/human_data_final.jsonl")
    other_news("data/travel/news3","datasets/human/final/human_data_final.jsonl")
    other_news("data/travel/news4","datasets/human/final/human_data_final.jsonl")
    other_news("data/world/news1","datasets/human/final/human_data_final.jsonl")
    
if __name__ == "__main__":
    main()
    # Depois de correr o script, lê o ficheiro JSONL de volta
    # Depois de correr o script, lê o ficheiro JSONL de volta
    #with open("datasets/human/human_data.jsonl", "r", encoding="utf-8") as f:
    #    first_line = f.readline()
    #    data = json.loads(first_line)
    #    print("Texto do primeiro item:")
    #    print(data["text"][:1000])