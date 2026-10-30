import os
import joblib
import pandas as pd
import zstandard as zstd

from Código.Machine_learning.Features.feature_extractor import FeatureExtractor

AI_DIR = "metrics/unseen_test/AI_text"

OUTPUT_CSV = (
    "metrics/unseen_test/"
    "unseen_features_multiclass.csv"
)

REF_PATH = (
    "AI_model/features_ai/"
    "reference_models_ai.joblib"
)

BATCH_SIZE = 500

def load_ai_folder(folder):
    records = []

    if not os.path.isdir(folder):
        print(
            f"[WARNING] AI folder not found: {folder}"
        )
        return records

    for root, _, files in os.walk(folder):

        for fname in sorted(files):

            if not fname.lower().endswith(".txt"):
                continue

            path = os.path.join(root, fname)

            with open(
                path,
                "r",
                encoding="utf-8",
                errors="ignore"
            ) as f:

                text = f.read().strip()

            if not text:
                print(
                    f"[SKIP] Empty file: {path}"
                )
                continue

            relative_dir = os.path.relpath(
                root,
                folder
            )

            label = relative_dir.split(
                os.sep
            )[0]

            relative_path = os.path.relpath(
                path,
                folder
            )

            doc_id = os.path.splitext(
                relative_path
            )[0].replace(
                os.sep,
                "_"
            )

            records.append({
                "text": text,
                "label": label,
                "doc_id": doc_id
            })

    return records

if __name__ == "__main__":

    print("=" * 70)
    print("UNSEEN MULTICLASS FEATURE EXTRACTION")
    print("=" * 70)

    print(
        f"\nLoading AI data from:\n{AI_DIR}"
    )

    records = load_ai_folder(
        AI_DIR
    )

    if not records:
        raise SystemExit(
            "No .txt files found. "
            "Check AI_DIR and its subfolders."
        )

    df = pd.DataFrame(
        records
    )

    print(
        f"\nLoaded {len(df):,} documents."
    )

    print("\nClass distribution:")

    print(
        df["label"]
        .value_counts()
        .sort_index()
    )

    print(
        f"\nNumber of classes: "
        f"{df['label'].nunique()}"
    )

    print(
        f"\nLoading EXISTING reference models from:"
        f"\n{REF_PATH}"
    )

    if not os.path.exists(REF_PATH):

        raise SystemExit(
            f"\nERROR: {REF_PATH} not found.\n"
            "The same reference models used during training "
            "must be reused."
        )

    ref_saved = joblib.load(
        REF_PATH
    )

    reference_models = {
        "ai_bytes": ref_saved["ai_bytes"],

        "ai_dict": zstd.ZstdCompressionDict(
            ref_saved["ai_dict_bytes"]
        ),
    }

    extractor = FeatureExtractor(
        reference_models=reference_models
    )

    texts = df["text"].tolist()
    labels = df["label"].tolist()
    doc_ids = df["doc_id"].tolist()

    feature_dfs = []

    print(
        f"\nExtracting features in batches "
        f"of {BATCH_SIZE}..."
    )

    for start in range(
        0,
        len(texts),
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(texts)
        )

        batch_texts = texts[
            start:end
        ]

        batch_labels = labels[
            start:end
        ]

        batch_doc_ids = doc_ids[
            start:end
        ]

        df_batch = extractor.extract_dataframe(
            batch_texts,
            batch_labels
        )

        df_batch["doc_id"] = (
            batch_doc_ids
        )

        feature_dfs.append(
            df_batch
        )

        print(
            f"  Processed "
            f"{end:,}/{len(texts):,}"
        )

    df_features = pd.concat(
        feature_dfs,
        ignore_index=True
    )

    feature_columns = [
        col
        for col in df_features.columns
        if col not in [
            "label",
            "doc_id"
        ]
    ]

    df_features = df_features[
        feature_columns
        + ["label", "doc_id"]
    ]

    df_features.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

    print(
        f"\nSaved:\n{OUTPUT_CSV}"
    )

    print(
        f"\nRows: {len(df_features):,}"
    )

    print(
        f"Columns: {len(df_features.columns)}"
    )

    print(
        "\nClasses:"
    )

    print(
        df_features["label"]
        .value_counts()
        .sort_index()
    )

    print(
        "\nRaw text was NOT saved."
    )