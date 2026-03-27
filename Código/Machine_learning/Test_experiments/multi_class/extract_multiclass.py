from feature_extractor import FeatureExtractor
import json
import os
import joblib
import pandas as pd
import zstandard as zstd
from sklearn.model_selection import train_test_split


def load_jsonl_multiclass(path, default_label="human"):
    """
    Load JSONL for multiclass.
    - Human files: label='human', no model field
    - AI files:    label='ai', model='llama'/'gpt_oss'/'deepseek'
                   → use model name as the class label
    """
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            label = obj.get("label", default_label)

            if label == "ai":
                # Use model name as the class — what we actually want to predict
                class_label = obj.get("model", "unknown_ai")
            else:
                class_label = "human"

            records.append({
                "text":        obj["text"],
                "label":       class_label,
            })
    return pd.DataFrame(records)


def build_reference_bytes(texts: list, max_chars: int = 500_000) -> bytes:
    corpus = " ".join(texts)[:max_chars]
    return corpus.encode("utf-8")


def build_reference_dict(texts: list, dict_size: int = 112640) -> zstd.ZstdCompressionDict:
    samples = [t.encode("utf-8") for t in texts]
    samples = [s for s in samples if len(s) >= 64]
    return zstd.train_dictionary(dict_size, samples)


# ── 1. Load data with model-level labels ──────────────────────────────────────

df_human = load_jsonl_multiclass("../human_corpus_final.jsonl")
print(f"Human    : {len(df_human)}")

# AI files — each text gets labelled by its model name
AI_DIR = "../Dataset"
ai_files = [
    os.path.join(AI_DIR, "llama.jsonl"),
    os.path.join(AI_DIR, "gpt_oss.jsonl"),
    os.path.join(AI_DIR, "deepseek.jsonl"),
]

df_ai_parts = []
for path in ai_files:
    if not os.path.exists(path):
        print(f"[WARNING] {path} not found")
        continue
    df_part = load_jsonl_multiclass(path)
    print(f"  {path}: {len(df_part)} samples")
    print(f"    Labels: {df_part['label'].value_counts().to_dict()}")
    df_ai_parts.append(df_part)

df_ai = pd.concat(df_ai_parts, ignore_index=True)

# Check what model names were found
print(f"\nAll classes found:")
df_all = pd.concat([df_human, df_ai], ignore_index=True)
print(df_all["label"].value_counts())

# ── 2. Merge and balance ──────────────────────────────────────────────────────
df_raw = pd.concat([df_human, df_ai], ignore_index=True)
df_raw = df_raw.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\nClass distribution:\n{df_raw['label'].value_counts()}\n")

# Balance — sample equal amounts per class
MIN_CLASS = df_raw["label"].value_counts().min()
MAX_PER_CLASS = min(MIN_CLASS, 20_000)  # cap per class

df_balanced = (
    df_raw.groupby("label", group_keys=False)
    .sample(n=MAX_PER_CLASS, random_state=42)
    .reset_index(drop=True)
)

print(f"Balanced distribution:\n{df_balanced['label'].value_counts()}\n")

# ── 3. Reference split ────────────────────────────────────────────────────────
REFERENCE_SIZE = 0.01
df_ref, df_train = train_test_split(
    df_balanced, test_size=1 - REFERENCE_SIZE,
    stratify=df_balanced["label"], random_state=42
)

# Build reference from all human texts in reference split
human_ref_texts = df_ref[df_ref["label"] == "human"]["text"].tolist()
ai_ref_texts    = df_ref[df_ref["label"] != "human"]["text"].tolist()

print("Building reference models...")
reference_models = {
    "human_bytes": build_reference_bytes(human_ref_texts),
    "human_dict":  build_reference_dict(human_ref_texts),
    "ai_bytes":    build_reference_bytes(ai_ref_texts),
    "ai_dict":     build_reference_dict(ai_ref_texts),
}
print("Done.")

# ── 4. Extract features ───────────────────────────────────────────────────────
FEATURES_PATH = "features_multiclass.csv"

if os.path.exists(FEATURES_PATH):
    print(f"{FEATURES_PATH} already exists, skipping extraction.")
else:
    print("Extracting features...")
    extractor = FeatureExtractor(reference_models=reference_models)
    df_feat = extractor.extract_dataframe(
        df_train["text"].tolist(),
        df_train["label"].tolist()
    )
    df_feat.to_csv(FEATURES_PATH, index=False)

    saveable = {
        "human_bytes":      reference_models["human_bytes"],
        "human_dict_bytes": reference_models["human_dict"].as_bytes(),
        "ai_bytes":         reference_models["ai_bytes"],
        "ai_dict_bytes":    reference_models["ai_dict"].as_bytes(),
    }
    joblib.dump(saveable, "reference_models_multiclass.joblib")
    print(f"Done. Saved to {FEATURES_PATH}")