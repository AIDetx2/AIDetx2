from Código.Machine_learning.Features.feature_extractor import FeatureExtractor
import json
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
import zstandard as zstd

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BLOCK_SIZES = [50, 100, 200, 500]
REFERENCE_SIZE = 0.01

AI_DIR = "../../Dataset/AI"

# ─────────────────────────────────────────────
# LOAD AI DATA
# ─────────────────────────────────────────────
def load_ai_jsonl(path):
    MODEL_NAME_MAP = {
        "meta-llama/Meta-Llama-3.1-8B-Instruct": "llama",
        "openai/gpt-oss-20b": "gpt_oss",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": "deepseek",
        "mistralai/Mistral-7B-Instruct-v0.3": "mistral",
        "mistralai/Mistral-Nemo-Instruct-2407": "mistral_nemo",
    }

    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            label = MODEL_NAME_MAP.get(obj.get("model", "unknown"), "unknown")

            records.append({
                "text": obj["text"],
                "label": label,
                "doc_id": f"{label}_{i}"
            })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────
# BLOCKING (TEST ONLY)
# ─────────────────────────────────────────────
def split_into_blocks(text, block_size, stride):
    words = text.split()
    if len(words) < block_size:
        return []

    return [
        " ".join(words[i:i + block_size])
        for i in range(0, len(words) - block_size + 1, stride)
    ]


def expand_test(df, block_size, stride):
    rows = []

    for _, row in df.iterrows():
        blocks = split_into_blocks(row["text"], block_size, stride)

        for b in blocks:
            rows.append({
                "text": b,
                "label": row["label"],
                "doc_id": row["doc_id"]
            })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# REFERENCE MODELS (ONLY TRAIN SET)
# ─────────────────────────────────────────────
def build_reference_bytes(texts, max_chars=500_000):
    return " ".join(texts)[:max_chars].encode("utf-8")


def build_reference_dict(texts, dict_size=112640):
    samples = [t.encode("utf-8") for t in texts if len(t) >= 64]
    return zstd.train_dictionary(dict_size, samples)


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
ai_files = [
    "llama.jsonl",
    "gpt_oss.jsonl",
    "deepseek.jsonl",
    "mistral7b.jsonl",
    "mistral_nemo_up.jsonl",
]

df_ai = pd.concat([
    load_ai_jsonl(os.path.join(AI_DIR, f))
    for f in ai_files if os.path.exists(os.path.join(AI_DIR, f))
], ignore_index=True)

print(f"Total AI samples: {len(df_ai)}")


# ─────────────────────────────────────────────
# DOC-LEVEL SPLIT (CRITICAL)
# ─────────────────────────────────────────────
df_docs = df_ai.groupby("doc_id").first().reset_index()

df_train_docs, df_temp_docs = train_test_split(
    df_docs,
    test_size=0.30,
    random_state=42,
    stratify=df_docs["label"]
)

df_val_docs, df_test_docs = train_test_split(
    df_temp_docs,
    test_size=0.50,
    random_state=42,
    stratify=df_temp_docs["label"]
)

df_train = df_ai[df_ai["doc_id"].isin(df_train_docs["doc_id"])]
df_val   = df_ai[df_ai["doc_id"].isin(df_val_docs["doc_id"])]
df_test  = df_ai[df_ai["doc_id"].isin(df_test_docs["doc_id"])]

print(f"Train docs: {df_train['doc_id'].nunique()}")
print(f"Val docs:   {df_val['doc_id'].nunique()}")
print(f"Test docs:  {df_test['doc_id'].nunique()}")


# ─────────────────────────────────────────────
# REFERENCE MODELS (FROM TRAIN ONLY)
# ─────────────────────────────────────────────
df_ref = df_train.groupby("doc_id").first().sample(frac=REFERENCE_SIZE, random_state=42)

reference_models = {
    "ai_bytes": build_reference_bytes(df_ref["text"].tolist()),
    "ai_dict": build_reference_dict(df_ref["text"].tolist()),
}

print("Reference models built.")


# ─────────────────────────────────────────────
# FEATURE EXTRACTION (TRAIN / VAL → FULL TEXT, NO BLOCKS)
# ─────────────────────────────────────────────
extractor = FeatureExtractor(reference_models=reference_models)

df_train_feat = extractor.extract_dataframe(
    df_train["text"].tolist(),
    df_train["label"].tolist()
)
df_train_feat["doc_id"] = df_train["doc_id"].values

df_val_feat = extractor.extract_dataframe(
    df_val["text"].tolist(),
    df_val["label"].tolist()
)
df_val_feat["doc_id"] = df_val["doc_id"].values

df_train_feat.to_csv("features_train_ai.csv", index=False)
df_val_feat.to_csv("features_val_ai.csv", index=False)


# ─────────────────────────────────────────────
# TEST SET → BLOCKS ONLY (PER BLOCK SIZE)
# ─────────────────────────────────────────────
for BLOCK_SIZE in BLOCK_SIZES:
    STRIDE = int(BLOCK_SIZE * 0.5)

    print(f"\nTesting BLOCK_SIZE={BLOCK_SIZE}, STRIDE={STRIDE}")

    test_blocks = expand_test(df_test, BLOCK_SIZE, STRIDE)

    df_test_feat = extractor.extract_dataframe(
        test_blocks["text"].tolist(),
        test_blocks["label"].tolist()
    )

    df_test_feat["doc_id"] = test_blocks["doc_id"].values

    filename = f"features_test_ai_ids{BLOCK_SIZE}.csv"
    df_test_feat.to_csv(filename, index=False)

    print(f"Saved {filename} ({len(df_test_feat)} blocks)")


# ─────────────────────────────────────────────
# SAVE REFERENCE MODELS
# ─────────────────────────────────────────────
joblib.dump({
    "ai_bytes": reference_models["ai_bytes"],
    "ai_dict_bytes": reference_models["ai_dict"].as_bytes(),
}, "reference_models_ai.joblib")

print("\nDONE 🚀")