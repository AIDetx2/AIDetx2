import pandas as pd
import numpy as np
import hashlib
from collections import Counter

TRAIN_PATH = "Blocks_final/features_train_ids_updated.csv"
VAL_PATH   = "Blocks_final/features_val_ids_updated.csv"
TEST_PATH  = "Blocks_final/features_test_full.csv"

DOC_ID_COL = "doc_id" 
LABEL_COL  = "label"

print("Loading datasets...")

df_train = pd.read_csv(TRAIN_PATH)
df_val   = pd.read_csv(VAL_PATH)
df_test  = pd.read_csv(TEST_PATH)

print("Train:", df_train.shape)
print("Val:  ", df_val.shape)
print("Test: ", df_test.shape)

def check_doc_overlap(df1, df2, name1, name2):
    if DOC_ID_COL not in df1.columns or DOC_ID_COL not in df2.columns:
        print(f"⚠️ Skipping doc_id check between {name1} and {name2}")
        return

    docs1 = set(df1[DOC_ID_COL])
    docs2 = set(df2[DOC_ID_COL])

    overlap = docs1.intersection(docs2)

    print(f"\n📄 Doc overlap: {name1} ↔ {name2}")
    print(f"Overlap count: {len(overlap)}")

    if len(overlap) > 0:
        print("⚠️ LEAKAGE DETECTED!")
    else:
        print("✅ No leakage")

check_doc_overlap(df_train, df_val, "Train", "Val")
check_doc_overlap(df_train, df_test, "Train", "Test")
check_doc_overlap(df_val, df_test, "Val", "Test")


def hash_dataframe(df):
    """Hash each row into a string"""
    return df.apply(lambda row: hashlib.md5(
        pd.util.hash_pandas_object(row, index=False).values
    ).hexdigest(), axis=1)

def check_row_overlap(df1, df2, name1, name2):
    print(f"\n📦 Row overlap: {name1} ↔ {name2}")

    drop_cols = [LABEL_COL]
    if DOC_ID_COL in df1.columns:
        drop_cols.append(DOC_ID_COL)

    df1_feat = df1.drop(columns=drop_cols, errors="ignore")
    df2_feat = df2.drop(columns=drop_cols, errors="ignore")

    h1 = set(hash_dataframe(df1_feat))
    h2 = set(hash_dataframe(df2_feat))

    overlap = h1.intersection(h2)

    print(f"Exact duplicate rows: {len(overlap)}")

    if len(overlap) > 0:
        print("⚠️ POSSIBLE LEAKAGE!")
    else:
        print("✅ No duplicates")

check_row_overlap(df_train, df_val, "Train", "Val")
check_row_overlap(df_train, df_test, "Train", "Test")
check_row_overlap(df_val, df_test, "Val", "Test")

def check_distribution(df, name):
    print(f"\n📊 Label distribution: {name}")
    print(Counter(df[LABEL_COL]))

check_distribution(df_train, "Train")
check_distribution(df_val, "Val")
check_distribution(df_test, "Test")

def check_internal_duplicates(df, name):
    print(f"\n🔁 Internal duplicates: {name}")

    drop_cols = [LABEL_COL]
    if DOC_ID_COL in df.columns:
        drop_cols.append(DOC_ID_COL)

    df_feat = df.drop(columns=drop_cols, errors="ignore")

    dup_count = df_feat.duplicated().sum()
    print(f"Duplicate rows inside {name}: {dup_count}")

check_internal_duplicates(df_train, "Train")
check_internal_duplicates(df_val, "Val")
check_internal_duplicates(df_test, "Test")


print("\n✅ Leakage check completed.")