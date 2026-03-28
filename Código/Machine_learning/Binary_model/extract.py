from Features.feature_extractor_binary import FeatureExtractor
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

def build_reference_dict(texts: list, dict_size: int = 112640) -> zstd.ZstdCompressionDict:
    samples = [t.encode("utf-8") for t in texts]
    # zstd requires each sample to be reasonably sized
    samples = [s for s in samples if len(s) >= 64]
    return zstd.train_dictionary(dict_size, samples)



#HUMAN_DIR = "..\\..\\Dataset\\Human"
HUMAN_DIR = "../Dataset/Human"
# ── 1. Load data ──────────────────────────────────────────────────────────────
df_human = load_jsonl(os.path.join(HUMAN_DIR, "human_corpus_final.jsonl"), label=0, label_name="human")
print(f"Human samples : {len(df_human)}")

#AI_DIR = "..\\..\\Dataset\\AI"
AI_DIR = "../Dataset/AI"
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
    "human_bytes": build_reference_bytes(df_human_ref["text"].tolist()),
    "human_dict":  build_reference_dict(df_human_ref["text"].tolist()),
    "ai_bytes":    build_reference_bytes(df_ai_ref["text"].tolist()),
    "ai_dict":     build_reference_dict(df_ai_ref["text"].tolist()),
}
print(f"  Human bytes    : {len(reference_models['human_bytes']):,} bytes")
print(f"  Human dict     : {len(reference_models['human_dict'].as_bytes()):,} bytes")
print(f"  AI bytes       : {len(reference_models['ai_bytes']):,} bytes")
print(f"  AI dict        : {len(reference_models['ai_dict'].as_bytes()):,} bytes")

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
if os.path.exists("features_4.csv"):
    print("features_3.csv already exists, skipping extraction.")
    print("Delete features_3.csv to re-extract.")
else:
    print("Extracting features...")
    extractor = FeatureExtractor(reference_models=reference_models)
    df = extractor.extract_dataframe(
        df_raw["text"].tolist(),
        df_raw["label"].tolist()
    )
    df.to_csv("features_4.csv", index=False)
    saveable = {
    "human_bytes":      reference_models["human_bytes"],
    "human_dict_bytes": reference_models["human_dict"].as_bytes(),
    "ai_bytes":         reference_models["ai_bytes"],
    "ai_dict_bytes":    reference_models["ai_dict"].as_bytes(),
}
    joblib.dump(saveable, "reference_models_4.joblib")
    print(f"Done. Saved {df.shape[0]} rows, {df.shape[1]} columns to features_4.csv")