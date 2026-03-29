from Features.feature_extractor_binary import FeatureExtractor
import json
import os
import joblib
#import vomm
import pandas as pd
from sklearn.model_selection import train_test_split
import zstandard as zstd


def load_ai_jsonl(path):
    """Load AI JSONL using model name as label."""
    MODEL_NAME_MAP = {
        "meta-llama/Meta-Llama-3.1-8B-Instruct":    "llama",
        "openai/gpt-oss-20b":                        "gpt_oss",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": "deepseek",
        "mistralai/Mistral-7B-Instruct-v0.3":       "mistral",
    }
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            raw_model   = obj.get("model", "unknown")
            class_label = MODEL_NAME_MAP.get(raw_model, raw_model)
            records.append({
                "text":  obj["text"],
                "label": class_label,
            })
    return pd.DataFrame(records)

""" def build_reference_model(texts: list, order: int, max_chars: int = 500_000):
    corpus = " ".join(texts)
    corpus = corpus[:max_chars]  # cap to avoid MemoryError
    data = [ord(c) for c in corpus]
    model = vomm.ppm()
    model.fit(data, d=order)
    return model """

def build_reference_bytes(texts: list, max_chars: int = 500_000) -> bytes:
    """Concatenate texts and return as bytes for zstd reference compression."""
    corpus = " ".join(texts)
    corpus = corpus[:max_chars]
    return corpus.encode("utf-8") 

def build_reference_dict(texts: list, dict_size: int = 112640) -> zstd.ZstdCompressionDict:
    samples = [t.encode("utf-8") for t in texts]
    # zstd requires each sample to be reasonably sized
    samples = [s for s in samples if len(s) >= 64]
    return zstd.train_dictionary(dict_size, samples)



""" # ── 1. Load data ──────────────────────────────────────────────────────────────
df_human = load_jsonl("human_corpus_final.jsonl", label=0, label_name="human")
print(f"Human samples : {len(df_human)}") """

#AI_DIR = "..\\Dataset\\AI"
AI_DIR = "../../Dataset/AI"
ai_files = [
    os.path.join(AI_DIR, "llama.jsonl"),
    os.path.join(AI_DIR, "gpt_oss.jsonl"),
    os.path.join(AI_DIR, "deepseek.jsonl"),
    os.path.join(AI_DIR, "mistral7b.jsonl"),
]

df_ai_parts = []
for path in ai_files:
    if not os.path.exists(path):
        print(f"[WARNING] File not found, skipping: {path}")
        continue
    df_part = load_ai_jsonl(path)
    print(f"  {path}: {len(df_part)} samples")
    df_ai_parts.append(df_part)

df_ai = pd.concat(df_ai_parts, ignore_index=True)
print(f"\nClass distribution:\n{df_ai['label'].value_counts()}\n")

# ── 2. Split off reference data (5% of each class, never used for training) ───
REFERENCE_SIZE = 0.01

df_ai_ref, df_ai_train = train_test_split(
    df_ai, test_size=1-REFERENCE_SIZE, random_state=42
)

print(f"\nReference split:")
print(f"  AI     — reference: {len(df_ai_ref)},    training: {len(df_ai_train)}")

# ── 3. Build PPM reference models ─────────────────────────────────────────────

print("\nBuilding reference bytes...")
reference_models = {
    "ai_bytes":    build_reference_bytes(df_ai_ref["text"].tolist()),
    "ai_dict":     build_reference_dict(df_ai_ref["text"].tolist()),
}
print(f"  AI bytes       : {len(reference_models['ai_bytes']):,} bytes")
print(f"  AI dict        : {len(reference_models['ai_dict'].as_bytes()):,} bytes")


""" MIN_CLASS = df_ai_train["label"].value_counts().min()
MAX_PER_CLASS = min(MIN_CLASS, 20_000)

df_raw = pd.concat([
    df_ai_train[df_ai_train["label"] == cls].sample(MAX_PER_CLASS, random_state=42)
    for cls in df_ai_train["label"].unique()
], ignore_index=True)
df_raw = df_raw.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Balanced training pool:\n{df_raw['label'].value_counts()}\n") """

# ── 4. Use all training samples (no max per class) ───────────────────────────
df_raw = df_ai_train.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Training pool (unbalanced):\n{df_raw['label'].value_counts()}\n")

# ── 5. Extract features ───────────────────────────────────────────────────────
if os.path.exists("features_ai.csv"):
    print("features_ai.csv already exists, skipping extraction.")
    print("Delete features_ai.csv to re-extract.")
else:
    print("Extracting features...")
    extractor = FeatureExtractor(reference_models=reference_models)
    df = extractor.extract_dataframe(
        df_raw["text"].tolist(),
        df_raw["label"].tolist()
    )
    df.to_csv("features_ai.csv", index=False)
    saveable = {
    "ai_bytes":         reference_models["ai_bytes"],
    "ai_dict_bytes":    reference_models["ai_dict"].as_bytes(),
}
    joblib.dump(saveable, "reference_models_ai.joblib")
    print(f"Done. Saved {df.shape[0]} rows, {df.shape[1]} columns to features_ai.csv")
