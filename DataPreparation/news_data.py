import csv
import json
import os
import re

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
    """Clean text by removing unwanted escapes, newlines, and extra spaces."""
    
    text = text.replace('\\n', ' ')
    text = text.replace('\\t', ' ')
    text = text.replace('\\r', ' ')
    text = text.replace('\\\\', ' ')
    
    text = text.replace('\\', '')
    
    backslash_after = text.count('\\')
    if backslash_after > 0:
        print(f"⚠️ AINDA RESTAM {backslash_after} backslashes após limpeza!")
    
    text = re.sub(r'[\r\n\t]+', ' ', text)
    
    text = re.sub(r'\s+', ' ', text)
    
    text = text.strip()
    return text


def other_news(input_dir, output_jsonl, min_words=100):
    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    count_total = 0
    count_added = 0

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

                text = clean_text(text)
                word_count = len(text.split())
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

    print(f"Processed {count_total} files, added {count_added} (≥{min_words} words, cleaned) to {output_jsonl}")



def main():
    #bbc_news("data/bbc-news-data.csv", "datasets/human/human_data.jsonl")
    other_news("data/political_news_articles/news","datasets/human/human_data.jsonl")
    other_news("data/finance/news1","datasets/human/human_data.jsonl")
    """ other_news("data/finance/news2","datasets/human/human_data.jsonl")
    other_news("data/finance/news3","datasets/human/human_data.jsonl")
    other_news("data/finance/news4","datasets/human/human_data.jsonl")
    other_news("data/sports/news","datasets/human/human_data.jsonl")
    other_news("data/technology/news1","datasets/human/human_data.jsonl")
    other_news("data/technology/news2","datasets/human/human_data.jsonl")
    other_news("data/travel/news1","datasets/human/human_data.jsonl")
    other_news("data/travel/news2","datasets/human/human_data.jsonl")
    other_news("data/travel/news3","datasets/human/human_data.jsonl")
    other_news("data/travel/news4","datasets/human/human_data.jsonl")
    other_news("data/world/news1","datasets/human/human_data.jsonl")
 """
    
if __name__ == "__main__":
    #main()
    # Depois de correr o script, lê o ficheiro JSONL de volta
    # Depois de correr o script, lê o ficheiro JSONL de volta
    #with open("datasets/human/human_data.jsonl", "r", encoding="utf-8") as f:
    #    first_line = f.readline()
    #    data = json.loads(first_line)
    #    print("Texto do primeiro item:")
    #    print(data["text"][:1000])