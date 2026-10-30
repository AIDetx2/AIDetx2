from Código.Machine_learning.Features.feature_extractor import FeatureExtractor
import json
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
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
                "doc_id": obj.get("doc_id"),
                "text":  obj["text"],
                "label": label,
                "model": obj.get("model", label_name)
            })
    return pd.DataFrame(records)

def build_reference_bytes(texts: list, max_chars: int = 500_000) -> bytes:
    corpus = " ".join(texts)
    corpus = corpus[:max_chars]
    return corpus.encode("utf-8")

def build_reference_dict(texts: list, dict_size: int = 112640) -> zstd.ZstdCompressionDict:
    samples = [t.encode("utf-8") for t in texts]
    samples = [s for s in samples if len(s) >= 64]
    return zstd.train_dictionary(dict_size, samples)



#HUMAN_DIR = "..\\..\\Dataset\\Human"
HUMAN_DIR = "../../Dataset/Human"
df_human = load_jsonl(os.path.join(HUMAN_DIR, "human_corpus_ids.jsonl"), label=0, label_name="human")
print(f"Human samples : {len(df_human)}")

#AI_DIR = "..\\..\\Dataset\\AI"
AI_DIR = "../../Dataset/AI_Ids"
ai_files = [
    os.path.join(AI_DIR, "llama_ids.jsonl"),
    os.path.join(AI_DIR, "gpt_oss.jsonl"),
    os.path.join(AI_DIR, "deepseek_ids.jsonl"),
    os.path.join(AI_DIR, "mistral_7b_ids.jsonl"),
    os.path.join(AI_DIR, "mistral_nemo_ids_updated.jsonl"),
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

assert df_human["doc_id"].notna().all(), \
    "Human dataset contains missing doc_id!"

assert df_ai["doc_id"].notna().all(), \
    "AI dataset contains missing doc_id!"

print(f"Human unique documents: {df_human['doc_id'].nunique()}")
print(f"AI unique documents:    {df_ai['doc_id'].nunique()}")

REFERENCE_SIZE = 0.01

def split_reference_by_doc_id(df, reference_size=0.01, random_state=42):
    groups = df["doc_id"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=reference_size,
        random_state=random_state
    )

    train_idx, ref_idx = next(
        splitter.split(df, groups=groups)
    )

    df_ref = df.iloc[ref_idx].reset_index(drop=True)
    df_train = df.iloc[train_idx].reset_index(drop=True)

    return df_ref, df_train


df_human_ref, df_human_train = split_reference_by_doc_id(
    df_human,
    reference_size=REFERENCE_SIZE,
    random_state=42
)

df_ai_ref, df_ai_train = split_reference_by_doc_id(
    df_ai,
    reference_size=REFERENCE_SIZE,
    random_state=42
)

human_overlap = set(df_human_ref["doc_id"]) & set(df_human_train["doc_id"])
ai_overlap = set(df_ai_ref["doc_id"]) & set(df_ai_train["doc_id"])

print(f"\nReference/Training doc_id overlap:")
print(f"  Human: {len(human_overlap)}")
print(f"  AI:    {len(ai_overlap)}")
print(f"Reference human documents: {df_human_ref['doc_id'].nunique()}")
print(f"Reference AI documents:    {df_ai_ref['doc_id'].nunique()}")

assert len(human_overlap) == 0
assert len(ai_overlap) == 0

print(f"\nReference split:")
print(f"  Human  — reference: {len(df_human_ref)}, training: {len(df_human_train)}")
print(f"  AI     — reference: {len(df_ai_ref)},    training: {len(df_ai_train)}")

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

df_raw = pd.concat([df_human_train, df_ai_train], ignore_index=True)
df_raw = df_raw.sample(frac=1, random_state=42).reset_index(drop=True)

assert df_raw["doc_id"].notna().all(), "Some training samples have missing doc_id!"
print(f"Training documents: {df_raw['doc_id'].nunique()}")
print(f"Training samples:   {len(df_raw)}")
print(f"Training pool :\n{df_raw['label'].value_counts()}\n")

if os.path.exists("features_binary_allfeatures_wpos.csv"):
    print("features_binary.csv already exists, skipping extraction.")
    print("Delete features_binary.csv to re-extract.")
else:
    print("Extracting features...")
    extractor = FeatureExtractor(reference_models=reference_models)
    df = extractor.extract_dataframe(
        df_raw["text"].tolist(),
        df_raw["label"].tolist()
    )
    df["doc_id"] = df_raw["doc_id"].values
    df.to_csv("features_binary_allfeatures_wpos.csv", index=False)
    saveable = {
    "human_bytes":      reference_models["human_bytes"],
    "human_dict_bytes": reference_models["human_dict"].as_bytes(),
    "ai_bytes":         reference_models["ai_bytes"],
    "ai_dict_bytes":    reference_models["ai_dict"].as_bytes(),
}
    joblib.dump(saveable, "reference_models_binary_allfeatures_wpos.joblib")
    print(f"Done. Saved {df.shape[0]} rows, {df.shape[1]} columns to features_binary.csv")