import os
import joblib
import pandas as pd
import zstandard as zstd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from Código.Machine_learning.Features.feature_extractor import FeatureExtractor

HUMAN_DIR = "metrics/unseen_test/human_text"
AI_DIR = "metrics/unseen_test/AI_text"

OUTPUT_CSV = "metrics/unseen_test/domain_shift_features.csv"

REF_PATH = "Binary_model/reference_models_binary_final.joblib"

BATCH_SIZE = 500


def load_txt_folder(folder, label):
    records = []

    if not os.path.isdir(folder):
        print(f"[WARNING] {folder} not found — skipping.")
        return pd.DataFrame(columns=["text", "label", "doc_id"])

    for root, _, files in os.walk(folder):

        for fname in sorted(files):

            if not fname.lower().endswith(".txt"):
                continue

            path = os.path.join(root, fname)

            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read().strip()

            if not text:
                print(f"[SKIP] {path}: empty file")
                continue

            relative_path = os.path.relpath(path, folder)

            doc_id = os.path.splitext(relative_path)[0].replace(
                os.sep, "_"
            )

            records.append({
                "text": text,
                "label": label,
                "doc_id": doc_id
            })

    return pd.DataFrame(records)


if __name__ == "__main__":

    print(
        f"Loading unseen data from: "
        f"{HUMAN_DIR} (label=0) and {AI_DIR} (label=1)"
    )

    df_human = load_txt_folder(HUMAN_DIR, label=0)
    df_ai = load_txt_folder(AI_DIR, label=1)

    df = pd.concat(
        [df_human, df_ai],
        ignore_index=True
    )

    print(
        f"Loaded {len(df)} samples "
        f"({len(df_human)} human, {len(df_ai)} AI) "
        f"| {df['doc_id'].nunique()} unique doc_ids"
    )

    if df.empty:
        raise SystemExit(
            "No .txt files found in HUMAN_DIR or AI_DIR — "
            "check the paths."
        )

    print(
        f"Label distribution: "
        f"{df['label'].value_counts().to_dict()}"
    )

    print(
        f"\nLoading EXISTING reference models from: {REF_PATH}"
    )

    if not os.path.exists(REF_PATH):
        raise SystemExit(
            f"{REF_PATH} not found. This script must reuse the SAME "
            f"reference models used during original training."
        )

    ref_saved = joblib.load(REF_PATH)

    reference_models = {
        "human_bytes": ref_saved["human_bytes"],
        "human_dict": zstd.ZstdCompressionDict(
            ref_saved["human_dict_bytes"]
        ),
        "ai_bytes": ref_saved["ai_bytes"],
        "ai_dict": zstd.ZstdCompressionDict(
            ref_saved["ai_dict_bytes"]
        ),
    }

    extractor = FeatureExtractor(
        reference_models=reference_models
    )

    print(
        f"\nExtracting features in batches of {BATCH_SIZE}..."
    )

    feature_dfs = []

    texts = df["text"].tolist()
    labels = df["label"].tolist()
    doc_ids = df["doc_id"].tolist()

    for start in range(0, len(texts), BATCH_SIZE):

        end = min(
            start + BATCH_SIZE,
            len(texts)
        )

        batch_texts = texts[start:end]
        batch_labels = labels[start:end]
        batch_doc_ids = doc_ids[start:end]

        df_batch_feat = extractor.extract_dataframe(
            batch_texts,
            batch_labels
        )

        df_batch_feat["doc_id"] = batch_doc_ids

        feature_dfs.append(df_batch_feat)

        print(
            f"  Processed {end}/{len(texts)}"
        )

    df_features = pd.concat(
        feature_dfs,
        ignore_index=True
    )

    df_features.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print(
        f"\nSaved: {OUTPUT_CSV} "
        f"({len(df_features)} rows, "
        f"{len(df_features.columns)} columns)"
    )

    print(
        "\nRaw text was NOT saved to the CSV."
    )