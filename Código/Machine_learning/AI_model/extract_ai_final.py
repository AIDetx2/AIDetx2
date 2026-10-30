from Código.Machine_learning.Features.feature_extractor import FeatureExtractor
import json
import os
import hashlib
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
import zstandard as zstd

BATCH_SIZE = 5000
OUT_DIR = "features_final_ai"
os.makedirs(OUT_DIR, exist_ok=True)

def load_ai_jsonl(path):
    MODEL_NAME_MAP = {
        "meta-llama/Meta-Llama-3.1-8B-Instruct":    "llama",
        "openai/gpt-oss-20b":                        "gpt_oss",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": "deepseek",
        "mistralai/Mistral-7B-Instruct-v0.3":        "mistral",
        "mistralai/Mistral-Nemo-Instruct-2407":     "mistral_nemo",
    }

    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            obj = json.loads(line)

            raw_model = obj.get("model", "unknown")
            class_label = MODEL_NAME_MAP.get(raw_model, raw_model)

            doc_id = obj.get("doc_id")

            if doc_id is None:
                doc_id = (
                    f"{class_label}_"
                    f"{hashlib.md5(obj['text'].encode()).hexdigest()[:8]}"
                )

            records.append({
                "text": obj["text"],
                "label": class_label,
                "doc_id": doc_id,
            })

    return pd.DataFrame(records)


# reference models
def build_reference_bytes(texts, max_chars=500_000):
    return " ".join(texts)[:max_chars].encode("utf-8")


def build_reference_dict(texts, dict_size=112640):
    samples = [
        t.encode("utf-8")
        for t in texts
        if len(t) >= 64
    ]

    return zstd.train_dictionary(dict_size, samples)

def write_batch(
    extractor,
    texts,
    labels,
    doc_ids,
    filename,
    first_batch
):
    df_feat = extractor.extract_dataframe(
        texts,
        labels
    )

    df_feat["doc_id"] = doc_ids

    df_feat.to_csv(
        filename,
        mode="w" if first_batch else "a",
        header=first_batch,
        index=False
    )

AI_DIR = "../../Dataset/AI_Ids"

ai_files = [
    "llama_ids.jsonl",
    "gpt_oss.jsonl",
    "deepseek_ids.jsonl",
    "mistral_7b_ids.jsonl",
    "mistral_nemo_ids_updated.jsonl",
]

existing_files = [
    os.path.join(AI_DIR, f)
    for f in ai_files
    if os.path.exists(os.path.join(AI_DIR, f))
]

df_raw = pd.concat(
    [
        load_ai_jsonl(path)
        for path in existing_files
    ],
    ignore_index=True
)

print(f"Total documents: {df_raw['doc_id'].nunique()}")
print(f"Class distribution:")
print(df_raw["label"].value_counts())
print()

doc_label_map = (
    df_raw
    .groupby("doc_id")["label"]
    .first()
)

doc_ids = doc_label_map.index.to_numpy()
doc_labels = doc_label_map.values

train_ids, temp_ids, train_labels, temp_labels = train_test_split(
    doc_ids,
    doc_labels,
    test_size=0.30,
    stratify=doc_labels,
    random_state=42
)

val_ids, test_ids, _, _ = train_test_split(
    temp_ids,
    temp_labels,
    test_size=0.50,
    stratify=temp_labels,
    random_state=42
)

df_train = df_raw[df_raw["doc_id"].isin(train_ids)].copy()
df_val   = df_raw[df_raw["doc_id"].isin(val_ids)].copy()
df_test  = df_raw[df_raw["doc_id"].isin(test_ids)].copy()

print(
    f"Train docs: {len(train_ids)}, "
    f"Val docs: {len(val_ids)}, "
    f"Test docs: {len(test_ids)}"
)

for name, df in [
    ("Train", df_train),
    ("Val", df_val),
    ("Test", df_test)
]:
    counts = (
        df
        .drop_duplicates("doc_id")["label"]
        .value_counts()
    )

    print(f"{name} — {dict(counts)}")

REFERENCE_SIZE = 0.01

REF_PATH = os.path.join(
    OUT_DIR,
    "reference_models_ai.joblib"
)

if os.path.exists(REF_PATH):

    print("\nLoading existing reference models...")

    ref_saved = joblib.load(REF_PATH)

    reference_models = {
        "ai_bytes": ref_saved["ai_bytes"],
        "ai_dict": zstd.ZstdCompressionDict(
            ref_saved["ai_dict_bytes"]
        ),
    }

else:

    print("\nBuilding reference models...")

    df_train_ref, _ = train_test_split(
        df_train,
        test_size=1 - REFERENCE_SIZE,
        stratify=df_train["label"],
        random_state=42
    )

    reference_models = {
        "ai_bytes": build_reference_bytes(
            df_train_ref["text"].tolist()
        ),
        "ai_dict": build_reference_dict(
            df_train_ref["text"].tolist()
        ),
    }

    joblib.dump(
        {
            "ai_bytes": reference_models["ai_bytes"],
            "ai_dict_bytes": reference_models["ai_dict"].as_bytes(),
        },
        REF_PATH
    )

    print("Reference models saved")

extractor = FeatureExtractor(
    reference_models=reference_models
)

def extract_dataset(
    df,
    dataset_name,
    extractor,
    output_dir
):
    filename = os.path.join(
        output_dir,
        f"features_{dataset_name}_ai.csv"
    )

    ckpt_file = os.path.join(
        output_dir,
        f"features_{dataset_name}_ai.ckpt"
    )

    if os.path.exists(ckpt_file):

        with open(ckpt_file, "r") as f:
            processed_doc_ids = {
                line.strip()
                for line in f
                if line.strip()
            }

        print(
            f"\n[{dataset_name}] Resuming — "
            f"{len(processed_doc_ids)} documents already processed"
        )

        first_batch = not os.path.exists(filename)

    else:

        processed_doc_ids = set()

        if os.path.exists(filename):
            print(
                f"\n[{dataset_name}] Output already exists "
                f"without checkpoint. Skipping."
            )
            return

        first_batch = True

    total = 0

    batch_texts = []
    batch_labels = []
    batch_doc_ids = []

    for _, row in df.iterrows():

        doc_id = row["doc_id"]

        if doc_id in processed_doc_ids:
            continue

        batch_texts.append(row["text"])
        batch_labels.append(row["label"])
        batch_doc_ids.append(doc_id)

        if len(batch_texts) >= BATCH_SIZE:

            write_batch(
                extractor,
                batch_texts,
                batch_labels,
                batch_doc_ids,
                filename,
                first_batch
            )

            processed_doc_ids.update(batch_doc_ids)

            with open(ckpt_file, "a") as f:
                f.write(
                    "\n".join(batch_doc_ids) + "\n"
                )

            total += len(batch_texts)

            print(
                f"[{dataset_name}] "
                f"Processed {total} documents"
            )

            batch_texts = []
            batch_labels = []
            batch_doc_ids = []

            first_batch = False

    if batch_texts:

        write_batch(
            extractor,
            batch_texts,
            batch_labels,
            batch_doc_ids,
            filename,
            first_batch
        )

        processed_doc_ids.update(batch_doc_ids)

        with open(ckpt_file, "a") as f:
            f.write(
                "\n".join(batch_doc_ids) + "\n"
            )

        total += len(batch_texts)

    print(
        f"[{dataset_name}] Saved: {filename} "
        f"({total} documents processed)"
    )

    expected_docs = df["doc_id"].nunique()

    if len(processed_doc_ids) >= expected_docs:

        os.remove(ckpt_file)

        print(
            f"[{dataset_name}] "
            f"Checkpoint removed — extraction complete"
        )

print("\n════════════════════════════════════════")
print("FEATURE EXTRACTION")
print("════════════════════════════════════════")

extract_dataset(
    df_train,
    "train",
    extractor,
    OUT_DIR
)

extract_dataset(
    df_val,
    "val",
    extractor,
    OUT_DIR
)

extract_dataset(
    df_test,
    "test",
    extractor,
    OUT_DIR
)

print("\nDONE")