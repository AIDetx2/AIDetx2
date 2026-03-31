from Features.feature_extractor_binary import FeatureExtractor
import json
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
import zstandard as zstd


# ── CONFIG ────────────────────────────────────────────────────────────────
BLOCK_SIZE = 200
STRIDE = 100   # overlap (set = BLOCK_SIZE for no overlap)


# ── BLOCK FUNCTIONS ───────────────────────────────────────────────────────
def split_into_blocks(text, block_size, stride):
    words = text.split()
    if len(words) < block_size:
        return []

    blocks = []
    for i in range(0, len(words) - block_size + 1, stride):
        blocks.append(" ".join(words[i:i + block_size]))
    return blocks


def expand_dataset(df, block_size, stride):
    rows = []

    for _, row in df.iterrows():
        blocks = split_into_blocks(row["text"], block_size, stride)

        for b in blocks:
            rows.append({
                "text": b,
                "label": row["label"]
            })

    return pd.DataFrame(rows)


# ── LOAD DATA ─────────────────────────────────────────────────────────────
def load_jsonl(path, label, label_name):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            records.append({
                "text": obj["text"],
                "label": label,
                "model": obj.get("model", label_name)
            })
    return pd.DataFrame(records)


# ── REFERENCE MODELS ──────────────────────────────────────────────────────
def build_reference_bytes(texts, max_chars=500_000):
    return " ".join(texts)[:max_chars].encode("utf-8")


def build_reference_dict(texts, dict_size=112640):
    samples = [t.encode("utf-8") for t in texts if len(t) >= 64]
    return zstd.train_dictionary(dict_size, samples)


# ── LOAD DATASETS ─────────────────────────────────────────────────────────
#HUMAN_DIR = "../../Dataset/Human"
HUMAN_DIR = "..\\Dataset\\Human"
#AI_DIR = "../../Dataset/AI"
AI_DIR = "..\\Dataset\\AI"

df_human = load_jsonl(os.path.join(HUMAN_DIR, "human_corpus_final.jsonl"), 0, "human")

ai_files = ["llama.jsonl", "gpt_oss.jsonl", "deepseek.jsonl", "mistral7b.jsonl"]
df_ai = pd.concat([
    load_jsonl(os.path.join(AI_DIR, f), 1, f.split(".")[0])
    for f in ai_files if os.path.exists(os.path.join(AI_DIR, f))
], ignore_index=True)

print("Hello 1")
""" df_raw = pd.concat([df_human, df_ai], ignore_index=True)

print(f"Total samples: {len(df_raw)}") """

MAX_SAMPLES     = 50_000
SAMPLES_PER_CLASS = MAX_SAMPLES // 2

df_human = df_human.sample(min(SAMPLES_PER_CLASS, len(df_human)), random_state=42)
df_ai    = df_ai.sample(min(SAMPLES_PER_CLASS, len(df_ai)),    random_state=42)

print("Hello 2")
df_raw = pd.concat([df_human, df_ai], ignore_index=True)
df_raw = df_raw.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Total samples: {len(df_raw)}")
print(f"Distribution:\n{df_raw['label'].value_counts()}\n")

# ── SPLIT BEFORE BLOCKS (CRITICAL) ─────────────────────────────────────────
df_train, df_temp = train_test_split(
    df_raw, test_size=0.2, stratify=df_raw["label"], random_state=42
)

df_val, df_test = train_test_split(
    df_temp, test_size=0.5, stratify=df_temp["label"], random_state=42
)

print(f"Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}")


# ── BUILD REFERENCE MODELS (ONLY FROM TRAIN!) ──────────────────────────────
REFERENCE_SIZE = 0.01

df_train_ref, df_train_main = train_test_split(
    df_train, test_size=1-REFERENCE_SIZE, stratify=df_train["label"], random_state=42
)

reference_models = {
    "human_bytes": build_reference_bytes(df_train_ref[df_train_ref["label"] == 0]["text"].tolist()),
    "human_dict":  build_reference_dict(df_train_ref[df_train_ref["label"] == 0]["text"].tolist()),
    "ai_bytes":    build_reference_bytes(df_train_ref[df_train_ref["label"] == 1]["text"].tolist()),
    "ai_dict":     build_reference_dict(df_train_ref[df_train_ref["label"] == 1]["text"].tolist()),
}

print("Reference models built.")


# ── CREATE BLOCKS ──────────────────────────────────────────────────────────
train_blocks = expand_dataset(df_train_main, BLOCK_SIZE, STRIDE)
val_blocks   = expand_dataset(df_val,        BLOCK_SIZE, STRIDE)
test_blocks  = expand_dataset(df_test,       BLOCK_SIZE, STRIDE)

print(f"Blocks → Train: {len(train_blocks)}, Val: {len(val_blocks)}, Test: {len(test_blocks)}")


# ── FEATURE EXTRACTION ─────────────────────────────────────────────────────
extractor = FeatureExtractor(reference_models=reference_models)

df_train_feat = extractor.extract_dataframe(
    train_blocks["text"].tolist(),
    train_blocks["label"].tolist()
)

df_val_feat = extractor.extract_dataframe(
    val_blocks["text"].tolist(),
    val_blocks["label"].tolist()
)

df_test_feat = extractor.extract_dataframe(
    test_blocks["text"].tolist(),
    test_blocks["label"].tolist()
)


# ── SAVE ───────────────────────────────────────────────────────────────────
df_train_feat.to_csv("features_train.csv", index=False)
df_val_feat.to_csv("features_val.csv", index=False)
df_test_feat.to_csv("features_test.csv", index=False)

joblib.dump({
    "human_bytes": reference_models["human_bytes"],
    "human_dict_bytes": reference_models["human_dict"].as_bytes(),
    "ai_bytes": reference_models["ai_bytes"],
    "ai_dict_bytes": reference_models["ai_dict"].as_bytes(),
}, "reference_models_binary.joblib")

print("\nDONE 🚀")