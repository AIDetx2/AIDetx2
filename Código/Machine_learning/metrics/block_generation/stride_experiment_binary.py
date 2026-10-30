from Features.feature_extractor_binary import FeatureExtractor
import json
import os
import hashlib
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
import zstandard as zstd
import numpy as np

BLOCK_SIZES = [200]
FULL_TEST_SET_RATIOS = [0.5, 0.75]
SUBSAMPLED_RATIOS = [0.1, 0.25]
SUBSAMPLE_FRACTION = 0.095
SUBSAMPLE_RANDOM_STATE = 42
STRIDE_RATIOS = [0.1, 0.25, 0.5, 0.75]
BATCH_SIZE = 5000
OUTPUT_DIR = "stride_experiments"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def split_into_blocks(text, block_size, stride):
    words = text.split()
    if len(words) < block_size:
        return []
    return [
        " ".join(words[i:i + block_size])
        for i in range(0, len(words) - block_size + 1, stride)
    ]

def load_jsonl(path, label, label_name):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            doc_id = obj.get("doc_id")
            if doc_id is None:
                doc_id = f"{label_name}_{hashlib.md5(obj['text'].encode()).hexdigest()[:8]}"
            records.append({
                "text": obj["text"],
                "label": label,
                "doc_id": doc_id
            })
    return pd.DataFrame(records)

def build_reference_bytes(texts, max_chars=500_000):
    return " ".join(texts)[:max_chars].encode("utf-8")

def build_reference_dict(texts, dict_size=112640):
    samples = [t.encode("utf-8") for t in texts if len(t) >= 64]
    return zstd.train_dictionary(dict_size, samples)

def get_test_set_for_ratio(df_test, stride_ratio):
    if stride_ratio in FULL_TEST_SET_RATIOS:
        return df_test

    elif stride_ratio in SUBSAMPLED_RATIOS:
        rng = np.random.default_rng(SUBSAMPLE_RANDOM_STATE)
        unique_docs = df_test["doc_id"].unique()
        n_sample = int(len(unique_docs) * SUBSAMPLE_FRACTION)
        sampled_docs = rng.choice(unique_docs, size=n_sample, replace=False)
        subsample = df_test[df_test["doc_id"].isin(sampled_docs)]
        print(f"  [SUBSAMPLED] stride_ratio={stride_ratio}: using {len(sampled_docs):,} "
              f"of {len(unique_docs):,} test documents ({SUBSAMPLE_FRACTION:.1%})")
        return subsample

    else:
        raise ValueError(
            f"stride_ratio={stride_ratio} not in FULL_TEST_SET_RATIOS or "
            f"SUBSAMPLED_RATIOS — add it to one of them."
        )


HUMAN_DIR = "../../Dataset/Human"
AI_DIR = "../../Dataset/AI_Ids"

df_human = load_jsonl(os.path.join(HUMAN_DIR, "human_corpus_ids.jsonl"), 0, "human")

ai_files = ["llama_ids.jsonl", "gpt_oss.jsonl", "deepseek_ids.jsonl", "mistral_7b_ids.jsonl", "mistral_nemo_ids_updated.jsonl"]

df_ai = pd.concat([
    load_jsonl(os.path.join(AI_DIR, f), 1, f.split(".")[0])
    for f in ai_files if os.path.exists(os.path.join(AI_DIR, f))
], ignore_index=True)

df_raw = pd.concat([df_human, df_ai], ignore_index=True)

print(f"Total documents: {df_raw['doc_id'].nunique()}")

doc_label_map = df_raw.groupby("doc_id")["label"].first()
doc_ids = doc_label_map.index.to_numpy()
doc_labels = doc_label_map.values

train_ids, temp_ids, train_labels, temp_labels = train_test_split(
    doc_ids, doc_labels, test_size=0.30, stratify=doc_labels, random_state=42
)
val_ids, test_ids, _, _ = train_test_split(
    temp_ids, temp_labels, test_size=0.50, stratify=temp_labels, random_state=42
)

df_train = df_raw[df_raw["doc_id"].isin(train_ids)]
df_val   = df_raw[df_raw["doc_id"].isin(val_ids)]
df_test  = df_raw[df_raw["doc_id"].isin(test_ids)]

print(f"Train docs: {len(train_ids)}, Val docs: {len(val_ids)}, Test docs: {len(test_ids)}")

for name, df in [("Train", df_train), ("Val", df_val), ("Test", df_test)]:
    counts = df.drop_duplicates("doc_id")["label"].value_counts()
    print(f"{name} — Human: {counts.get(0, 0)}, AI: {counts.get(1, 0)}")

REFERENCE_SIZE = 0.01

df_train_ref, df_train_main = train_test_split(
    df_train, test_size=1 - REFERENCE_SIZE,
    stratify=df_train["label"], random_state=42
)

REF_PATH = "reference_models_binary_sequential.joblib"
if os.path.exists(REF_PATH):
    print("Loading existing reference models...")
    ref_saved = joblib.load(REF_PATH)
    reference_models = {
        "human_bytes": ref_saved["human_bytes"],
        "human_dict":  zstd.ZstdCompressionDict(ref_saved["human_dict_bytes"]),
        "ai_bytes":    ref_saved["ai_bytes"],
        "ai_dict":     zstd.ZstdCompressionDict(ref_saved["ai_dict_bytes"]),
    }
else:
    print("Building reference models...")
    reference_models = {
        "human_bytes": build_reference_bytes(df_train_ref[df_train_ref["label"] == 0]["text"].tolist()),
        "human_dict":  build_reference_dict(df_train_ref[df_train_ref["label"] == 0]["text"].tolist()),
        "ai_bytes":    build_reference_bytes(df_train_ref[df_train_ref["label"] == 1]["text"].tolist()),
        "ai_dict":     build_reference_dict(df_train_ref[df_train_ref["label"] == 1]["text"].tolist()),
    }
    joblib.dump({
        "human_bytes":      reference_models["human_bytes"],
        "human_dict_bytes": reference_models["human_dict"].as_bytes(),
        "ai_bytes":         reference_models["ai_bytes"],
        "ai_dict_bytes":    reference_models["ai_dict"].as_bytes(),
    }, REF_PATH)
    print("Reference models saved")

extractor = FeatureExtractor(reference_models=reference_models)

for BLOCK_SIZE in BLOCK_SIZES:
    for STRIDE_RATIO in STRIDE_RATIOS:
        STRIDE = int(BLOCK_SIZE * STRIDE_RATIO)
        df_test_ratio = get_test_set_for_ratio(df_test, STRIDE_RATIO)
        print(f"\n── Processing TEST with BLOCK_SIZE={BLOCK_SIZE}, STRIDE={STRIDE} (ratio={STRIDE_RATIO})")

        filename  = os.path.join(OUTPUT_DIR, f"features_test_ids_final_sequential_{BLOCK_SIZE}_stride{STRIDE}.csv")
        ckpt_file = os.path.join(OUTPUT_DIR, f"features_test_ids_final_sequential_{BLOCK_SIZE}_stride{STRIDE}.ckpt")

        if os.path.exists(ckpt_file):
            with open(ckpt_file, "r") as f:
                processed_doc_ids = set(f.read().splitlines())
            print(f"Resuming — {len(processed_doc_ids)} doc_ids already processed")
            first_batch = False
        else:
            processed_doc_ids = set()
            first_batch = True

        total_blocks = 0
        batch_texts, batch_labels, batch_doc_ids = [], [], []

        for idx, row in df_test_ratio.iterrows():
            if row["doc_id"] in processed_doc_ids:
                continue

            blocks = split_into_blocks(row["text"], BLOCK_SIZE, STRIDE)

            for b in blocks:
                batch_texts.append(b)
                batch_labels.append(row["label"])
                batch_doc_ids.append(row["doc_id"])

                if len(batch_texts) >= BATCH_SIZE:
                    df_batch_feat = extractor.extract_dataframe(batch_texts, batch_labels)
                    df_batch_feat["doc_id"] = batch_doc_ids

                    df_batch_feat.to_csv(
                        filename,
                        mode="w" if first_batch else "a",
                        header=first_batch,
                        index=False
                    )

                    completed = set(batch_doc_ids)
                    processed_doc_ids.update(completed)
                    with open(ckpt_file, "a") as f:
                        f.write("\n".join(completed) + "\n")

                    total_blocks += len(batch_texts)
                    print(f"Processed {total_blocks} blocks")

                    batch_texts, batch_labels, batch_doc_ids = [], [], []
                    first_batch = False

        if batch_texts:
            df_batch_feat = extractor.extract_dataframe(batch_texts, batch_labels)
            df_batch_feat["doc_id"] = batch_doc_ids

            df_batch_feat.to_csv(
                filename,
                mode="w" if first_batch else "a",
                header=first_batch,
                index=False
            )

            completed = set(batch_doc_ids)
            processed_doc_ids.update(completed)
            with open(ckpt_file, "a") as f:
                f.write("\n".join(completed) + "\n")

            total_blocks += len(batch_texts)

        print(f"Saved: {filename} ({total_blocks} blocks)")

        if len(processed_doc_ids) == len(df_test["doc_id"].unique()):
            os.remove(ckpt_file)
            print("Checkpoint removed — processing complete")

print("\nDONE")