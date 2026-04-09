from Features.feature_extractor_binary import FeatureExtractor
import json
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
import zstandard as zstd


# ── CONFIG ────────────────────────────────────────────────────────────────
BLOCK_SIZES = [50, 100, 200, 500]
STRIDE_RATIO = 0.5  # stride = block_size * ratio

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
                "label": row["label"],
                "doc_id": row["doc_id"]  # ✅ preserve original
            })

    return pd.DataFrame(rows)


def load_jsonl(path, label, label_name):
    records = []
    for i, line in enumerate(open(path, "r", encoding="utf-8")):
        obj = json.loads(line)

        # Use existing doc_id if present (human dataset)
        doc_id = obj.get("doc_id")

        # If not present (AI dataset), generate one
        if doc_id is None:
            doc_id = f"{label_name}_{i+1}"

        records.append({
            "text": obj["text"],
            "label": label,
            "model": obj.get("model", label_name),
            "doc_id": doc_id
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
HUMAN_DIR = "..\\..\\Dataset\\Human"
#AI_DIR = "../../Dataset/AI"
AI_DIR = "..\\..\\Dataset\\AI"

df_human = load_jsonl(os.path.join(HUMAN_DIR, "human_corpus_ids.jsonl"), 0, "human")

ai_files = ["llama.jsonl", "gpt_oss.jsonl", "deepseek.jsonl", "mistral7b.jsonl"]
df_ai = pd.concat([
    load_jsonl(os.path.join(AI_DIR, f), 1, f.split(".")[0])
    for f in ai_files if os.path.exists(os.path.join(AI_DIR, f))
], ignore_index=True)

df_raw = pd.concat([df_human, df_ai], ignore_index=True)

print(f"Total samples: {len(df_raw)}")


# ── SPLIT BEFORE BLOCKS (CRITICAL) ─────────────────────────────────────────
df_train, df_temp = train_test_split(
    df_raw, test_size=0.30, stratify=df_raw["label"], random_state=42
)

df_val, df_test = train_test_split(
    df_temp, test_size=0.50, stratify=df_temp["label"], random_state=42
)

print(f"Train: {len(df_train)} ({len(df_train)/len(df_raw):.0%})")
print(f"Val:   {len(df_val)} ({len(df_val)/len(df_raw):.0%})")
print(f"Test:  {len(df_test)} ({len(df_test)/len(df_raw):.0%})")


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
train_blocks = df_train_main.copy()
val_blocks   = df_val.copy()


# ── FEATURE EXTRACTION ─────────────────────────────────────────────────────
extractor = FeatureExtractor(reference_models=reference_models)

df_train_feat = extractor.extract_dataframe(
    train_blocks["text"].tolist(),
    train_blocks["label"].tolist()
)

df_train_feat["doc_id"] = train_blocks["doc_id"].values

df_val_feat = extractor.extract_dataframe(
    val_blocks["text"].tolist(),
    val_blocks["label"].tolist()
)

df_val_feat["doc_id"] = val_blocks["doc_id"].values

# ── SAVE ───────────────────────────────────────────────────────────────────
df_train_feat.to_csv("features_train.csv", index=False)
df_val_feat.to_csv("features_val.csv", index=False)

for BLOCK_SIZE in BLOCK_SIZES:
    STRIDE = int(BLOCK_SIZE * STRIDE_RATIO)

    print(f"\n── Processing TEST with BLOCK_SIZE={BLOCK_SIZE}, STRIDE={STRIDE}")

    test_blocks = expand_dataset(df_test, BLOCK_SIZE, STRIDE)

    print(f"Test blocks: {len(test_blocks)}")

    df_test_feat = extractor.extract_dataframe(
        test_blocks["text"].tolist(),
        test_blocks["label"].tolist()
    )
    df_test_feat["doc_id"] = test_blocks["doc_id"].values

    filename = f"features_test_{BLOCK_SIZE}.csv"
    df_test_feat.to_csv(filename, index=False)

    print(f"Saved: {filename}")

joblib.dump({
    "human_bytes": reference_models["human_bytes"],
    "human_dict_bytes": reference_models["human_dict"].as_bytes(),
    "ai_bytes": reference_models["ai_bytes"],
    "ai_dict_bytes": reference_models["ai_dict"].as_bytes(),
}, "reference_models_binary.joblib")

print("\nDONE 🚀")