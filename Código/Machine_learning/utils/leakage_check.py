import pandas as pd
import numpy as np
import hashlib
from collections import Counter

TRAIN_PATH = "Blocks_final/features_train_ids_updated.csv"
VAL_PATH   = "Blocks_final/features_val_ids_updated.csv"
TEST_PATH  = "Blocks_final/features_test_full.csv"

DOC_ID_COL = "doc_id"
LABEL_COL  = "label"


def check_doc_overlap(df1, df2, name1, name2, doc_id_col):
    if doc_id_col not in df1.columns or doc_id_col not in df2.columns:
        print(f"[SKIP] doc_id check between {name1} and {name2} (column missing)")
        return

    docs1 = set(df1[doc_id_col])
    docs2 = set(df2[doc_id_col])
    overlap = docs1.intersection(docs2)

    print(f"\nDoc overlap: {name1} <-> {name2}")
    print(f"Overlap count: {len(overlap)}")
    print("LEAKAGE DETECTED" if overlap else "No leakage")


def hash_dataframe(df):
    return df.apply(lambda row: hashlib.md5(
        pd.util.hash_pandas_object(row, index=False).values
    ).hexdigest(), axis=1)


def check_row_overlap(df1, df2, name1, name2, label_col, doc_id_col):
    print(f"\nRow overlap: {name1} <-> {name2}")

    drop_cols = [label_col]
    if doc_id_col in df1.columns:
        drop_cols.append(doc_id_col)

    df1_feat = df1.drop(columns=drop_cols, errors="ignore")
    df2_feat = df2.drop(columns=drop_cols, errors="ignore")

    h1 = set(hash_dataframe(df1_feat))
    h2 = set(hash_dataframe(df2_feat))
    overlap = h1.intersection(h2)

    print(f"Exact duplicate rows: {len(overlap)}")
    print("POSSIBLE LEAKAGE" if overlap else "No duplicates")


def check_distribution(df, name, label_col):
    print(f"\nLabel distribution: {name}")
    print(Counter(df[label_col]))


def check_internal_duplicates(df, name, label_col, doc_id_col):
    print(f"\nInternal duplicates: {name}")
    drop_cols = [label_col]
    if doc_id_col in df.columns:
        drop_cols.append(doc_id_col)
    df_feat = df.drop(columns=drop_cols, errors="ignore")
    dup_count = df_feat.duplicated().sum()
    print(f"Duplicate rows inside {name}: {dup_count}")


def run_leakage_check(train_path, val_path, test_path, label_col="label", doc_id_col="doc_id"):
    print("Loading datasets...")
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)

    print("Train:", df_train.shape)
    print("Val:  ", df_val.shape)
    print("Test: ", df_test.shape)

    print("\n== 1. DOCUMENT-LEVEL LEAKAGE ==")
    check_doc_overlap(df_train, df_val, "Train", "Val", doc_id_col)
    check_doc_overlap(df_train, df_test, "Train", "Test", doc_id_col)
    check_doc_overlap(df_val, df_test, "Val", "Test", doc_id_col)

    print("\n== 2. EXACT ROW DUPLICATES ==")
    check_row_overlap(df_train, df_val, "Train", "Val", label_col, doc_id_col)
    check_row_overlap(df_train, df_test, "Train", "Test", label_col, doc_id_col)
    check_row_overlap(df_val, df_test, "Val", "Test", label_col, doc_id_col)

    print("\n== 3. LABEL DISTRIBUTION (sanity check) ==")
    check_distribution(df_train, "Train", label_col)
    check_distribution(df_val, "Val", label_col)
    check_distribution(df_test, "Test", label_col)

    print("\n== 4. DUPLICATES WITHIN SAME SPLIT ==")
    check_internal_duplicates(df_train, "Train", label_col, doc_id_col)
    check_internal_duplicates(df_val, "Val", label_col, doc_id_col)
    check_internal_duplicates(df_test, "Test", label_col, doc_id_col)

    print("\nLeakage check completed.")


if __name__ == "__main__":
    run_leakage_check(TRAIN_PATH, VAL_PATH, TEST_PATH, LABEL_COL, DOC_ID_COL)