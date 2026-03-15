from feature_extractor import FeatureExtractor
import json
import os
import joblib
#import vomm
import pandas as pd
from sklearn.model_selection import train_test_split
import zstandard as zstd


def load_jsonl(path, label, label_name):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append({
                "text":  obj["text"],
                "label": label,
                "model": obj.get("model", label_name)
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

# ── 1. Load data ──────────────────────────────────────────────────────────────
df_human = load_jsonl("human_corpus_final.jsonl", label=0, label_name="human")
print(f"Human samples : {len(df_human)}")

AI_DIR = "Dataset"
ai_files = [
    os.path.join(AI_DIR, "llama.jsonl"),
    os.path.join(AI_DIR, "gpt_oss.jsonl"),
    os.path.join(AI_DIR, "deepseek.jsonl"),
]

df_ai_parts = []
for path in ai_files:
    if not os.path.exists(path):
        print(f"[WARNING] File not found, skipping: {path}")
        continue
    df_part = load_jsonl(path, label=1, label_name=os.path.splitext(os.path.basename(path))[0])
    print(f"  {path}: {len(df_part)} samples")
    df_ai_parts.append(df_part)

df_ai = pd.concat(df_ai_parts, ignore_index=True)
print(f"AI samples    : {len(df_ai)}")

# ── 2. Split off reference data (5% of each class, never used for training) ───
REFERENCE_SIZE = 0.01

df_human_ref,  df_human_train = train_test_split(
    df_human, test_size=1-REFERENCE_SIZE, random_state=42
)
df_ai_ref, df_ai_train = train_test_split(
    df_ai, test_size=1-REFERENCE_SIZE, random_state=42
)

print(f"\nReference split:")
print(f"  Human  — reference: {len(df_human_ref)}, training: {len(df_human_train)}")
print(f"  AI     — reference: {len(df_ai_ref)},    training: {len(df_ai_train)}")

# ── 3. Build PPM reference models ─────────────────────────────────────────────
""" 
print("\nBuilding reference models...")
reference_models = {
    "human": {
        1: build_reference_model(df_human_ref["text"].tolist(), order=1),
        2: build_reference_model(df_human_ref["text"].tolist(), order=2),
    },
    "ai": {
        1: build_reference_model(df_ai_ref["text"].tolist(), order=1),
        2: build_reference_model(df_ai_ref["text"].tolist(), order=2),
    },
}
print("Reference models built.") """

print("\nBuilding reference bytes...")
reference_models = {
    "human": build_reference_bytes(df_human_ref["text"].tolist()),
    "ai":    build_reference_bytes(df_ai_ref["text"].tolist()),
}
print(f"  Human reference: {len(reference_models['human']):,} bytes")
print(f"  AI reference   : {len(reference_models['ai']):,} bytes")

# ── 4. Merge and shuffle training data ───────────────────────────────────────
df_raw = pd.concat([df_human_train, df_ai_train], ignore_index=True)
df_raw = df_raw.sample(frac=1, random_state=42).reset_index(drop=True)

# ── 5. Cap dataset size (balanced) ───────────────────────────────────────────
MAX_SAMPLES = 50_000
samples_per_class = MAX_SAMPLES // 2

if len(df_raw) > MAX_SAMPLES:
    df_human_sample = df_raw[df_raw["label"] == 0].sample(
        min(samples_per_class, (df_raw["label"] == 0).sum()), random_state=42
    )
    df_ai_sample = df_raw[df_raw["label"] == 1].sample(
        min(samples_per_class, (df_raw["label"] == 1).sum()), random_state=42
    )
    df_raw = pd.concat([df_human_sample, df_ai_sample], ignore_index=True)
    df_raw = df_raw.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Capped to {len(df_raw)} samples (balanced)")

print(f"\nTraining pool:")
print(f"  Total         : {len(df_raw)}")
print(f"  Class distribution:\n{df_raw['label'].value_counts()}\n")


""" df_raw = pd.concat([df_human_train, df_ai_train], ignore_index=True)
df_raw = df_raw.sample(frac=1, random_state=42).reset_index(drop=True) """


# ── 5. Extract features ───────────────────────────────────────────────────────
if os.path.exists("features.csv"):
    print("features.csv already exists, skipping extraction.")
    print("Delete features.csv to re-extract.")
else:
    print("Extracting features...")
    extractor = FeatureExtractor(reference_models=reference_models)
    df = extractor.extract_dataframe(
        df_raw["text"].tolist(),
        df_raw["label"].tolist()
    )
    df.to_csv("features.csv", index=False)
    joblib.dump(reference_models, "reference_models.joblib")
    print(f"Done. Saved {df.shape[0]} rows, {df.shape[1]} columns to features.csv")