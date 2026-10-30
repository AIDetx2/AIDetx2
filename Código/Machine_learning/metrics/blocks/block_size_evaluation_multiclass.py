from operator import pos
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
from collections import Counter
from matplotlib.ticker import MaxNLocator

plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 15,
    "lines.linewidth": 2.5,
    "lines.markersize": 9,
})

def finish_axes(ax, y_nbins=5):
    """Fewer, larger y ticks + stride ratios as x ticks."""
    ax.yaxis.set_major_locator(MaxNLocator(nbins=y_nbins))
    ax.grid(True, alpha=0.4)


def padded_ylim(*series, pad=0.15):
    lo = min(s.min() for s in series)
    hi = max(s.max() for s in series)
    margin = (hi - lo) * pad if hi > lo else 0.01
    return lo - margin, hi + margin

MODEL_PATH = "../../AI_model/ai_model_hyperparam_tuning_final/model_MLP.joblib"
BLOCK_SIZES = [50, 100, 200, 500, 1000]
BLOCK_DIR = "blocks_ai"
FILENAME_PATTERN = "features_test_ai_{size}.csv"
FULL_TEXT_FILENAME = "features_test_ai_full.csv"
FULL_TEXT_SIZE = 1000

LABEL_COL = "label"
DOC_ID_COL = "doc_id"
OUTPUT_DIR = "block_eval_multiclass_output_lol"

LABEL_NAMES = {0: "deepseek", 1: "gpt_oss", 2: "llama", 3: "mistral7b", 4: 'mistral_nemo'}

os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_filename(size):
    if size == FULL_TEXT_SIZE:
        return os.path.join(BLOCK_DIR, FULL_TEXT_FILENAME)
    return os.path.join(BLOCK_DIR, FILENAME_PATTERN.format(size=size))

def evaluate_block_size(model, filename, size):
    df_test = pd.read_csv(filename)

    drop_cols = [LABEL_COL]
    has_doc_id = DOC_ID_COL in df_test.columns
    if has_doc_id:
        drop_cols.append(DOC_ID_COL)

    X_test = df_test.drop(columns=drop_cols)

    y_test_raw = df_test[LABEL_COL]

    NAME_TO_LABEL = {v: k for k, v in LABEL_NAMES.items()}

    if y_test_raw.map(lambda x: isinstance(x, str)).any():
        y_test = y_test_raw.map(NAME_TO_LABEL)
    else:
        y_test = pd.to_numeric(y_test_raw, errors="raise")

    if y_test.isna().any():
        unknown_labels = y_test_raw[y_test.isna()].unique()
        raise ValueError(f"Unknown labels found in {filename}: {unknown_labels}")

    y_test = y_test.astype(int)

    print("Label distribution:", Counter(y_test))
    print("Unique true labels:", sorted(y_test.unique()))

    y_pred = model.predict(X_test)
    y_pred = np.asarray(y_pred).astype(int)

    print("Unique predicted labels:", sorted(np.unique(y_pred)))

    all_labels = sorted(LABEL_NAMES.keys())
    target_names = [LABEL_NAMES[i] for i in all_labels]

    block_f1 = f1_score(
        y_test,
        y_pred,
        labels=all_labels,
        average="macro",
        zero_division=0
    )

    block_acc = accuracy_score(y_test, y_pred)

    report_block = classification_report(
        y_test,
        y_pred,
        labels=all_labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )

    cm_block = confusion_matrix(
        y_test,
        y_pred,
        labels=all_labels
    )

    print(f"\nBlock-level — Macro F1: {block_f1:.4f} | Acc: {block_acc:.4f}")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=all_labels,
            target_names=target_names,
            zero_division=0
        )
    )
    print("Confusion Matrix:\n", cm_block)

    per_class_block = {
        f"block_f1_{name}": report_block[name]["f1-score"]
        for name in target_names
    }

    if has_doc_id:
        df_test = df_test.copy()
        df_test["true_label"] = y_test.to_numpy()
        df_test["pred"] = y_pred

        y_true_doc = []
        y_pred_doc = []

        for doc_id, group in df_test.groupby(DOC_ID_COL):

            y_true_doc.append(int(group["true_label"].iloc[0]))

            majority_prediction = Counter(group["pred"]).most_common(1)[0][0]
            y_pred_doc.append(int(majority_prediction))

        y_true_doc = np.asarray(y_true_doc, dtype=int)
        y_pred_doc = np.asarray(y_pred_doc, dtype=int)

        print("Document true labels:", sorted(np.unique(y_true_doc)))
        print("Document predicted labels:", sorted(np.unique(y_pred_doc)))

        doc_f1 = f1_score(
            y_true_doc,
            y_pred_doc,
            labels=all_labels,
            average="macro",
            zero_division=0
        )

        doc_acc = accuracy_score(y_true_doc, y_pred_doc)

        report_doc = classification_report(
            y_true_doc,
            y_pred_doc,
            labels=all_labels,
            target_names=target_names,
            output_dict=True,
            zero_division=0
        )

        cm_doc = confusion_matrix(
            y_true_doc,
            y_pred_doc,
            labels=all_labels
        )

        print(f"\nDocument-level — Macro F1: {doc_f1:.4f} | Acc: {doc_acc:.4f}")
        print(
            classification_report(
                y_true_doc,
                y_pred_doc,
                labels=all_labels,
                target_names=target_names,
                zero_division=0
            )
        )
        print("Confusion Matrix:\n", cm_doc)

        per_class_doc = {
            f"doc_f1_{name}": report_doc[name]["f1-score"]
            for name in target_names
        }

    else:
        doc_f1 = None
        doc_acc = None

        per_class_doc = {
            f"doc_f1_{name}": None
            for name in target_names
        }

    errors = int(np.sum(y_test != y_pred))
    error_rate = errors / len(y_test)

    print(
        f"\nErrors: {errors}/{len(y_test)} "
        f"({error_rate:.2%})"
    )

    result = {
        "block_f1": block_f1,
        "block_acc": block_acc,
        "doc_f1": doc_f1,
        "doc_acc": doc_acc,
        "error_rate": error_rate,
    }

    result.update(per_class_block)
    result.update(per_class_doc)

    return result


if __name__ == "__main__":
    print(f"Loading model from: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)

    summary_results = []
    print("\n══ TESTING MODEL ACROSS BLOCK SIZES ═════════════════════")

    for size in BLOCK_SIZES:
        filename = get_filename(size)
        if not os.path.exists(filename):
            print(f"\n[SKIP] {filename} not found")
            continue

        print(f"\n── BLOCK SIZE: {size} ─────────────────────────")
        result = evaluate_block_size(model, filename, size)
        result["size"] = size
        summary_results.append(result)

    if not summary_results:
        raise SystemExit("No block-size files found — check BLOCK_DIR / FILENAME_PATTERN.")

    df_results = pd.DataFrame(summary_results)
    df_results.to_csv(os.path.join(OUTPUT_DIR, "block_size_results.csv"), index=False)

    print("\n══ FINAL SUMMARY ══════════════════════════════════════")
    print(df_results[["size", "block_f1", "block_acc", "doc_f1", "doc_acc", "error_rate"]])

    sizes = df_results["size"]

    def set_size_ticks(ax):
        ax.set_xticks(range(0, 1001, 200))
        ax.set_xlim(-25, 1025) 

    #Macro F1
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(sizes, df_results["block_f1"], marker='o', label="Block Macro F1")
    ax.plot(sizes, df_results["doc_f1"], marker='o', linestyle='--', label="Doc Macro F1")
    ax.set_xlabel("Block Size (words)")
    ax.set_ylabel("Macro F1 Score")
    set_size_ticks(ax)
    ax.set_ylim(*padded_ylim(df_results["block_f1"], df_results["doc_f1"]))
    finish_axes(ax)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "macro_f1_vs_block_size.png"), dpi=150)
    plt.close(fig)

    #Accuracy
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(sizes, df_results["block_acc"], marker='o', label="Block Acc")
    ax.plot(sizes, df_results["doc_acc"], marker='o', linestyle='--', label="Doc Acc")
    ax.set_xlabel("Block Size (words)")
    ax.set_ylabel("Accuracy")
    set_size_ticks(ax)
    ax.set_ylim(*padded_ylim(df_results["block_acc"], df_results["doc_acc"]))
    finish_axes(ax)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "accuracy_vs_block_size.png"), dpi=150)
    plt.close(fig)

    #Error rate
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(sizes, df_results["error_rate"], marker='o')
    ax.set_xlabel("Block Size (words)")
    ax.set_ylabel("Error Rate")
    set_size_ticks(ax)
    ax.set_ylim(*padded_ylim(df_results["error_rate"]))
    finish_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "error_rate.png"), dpi=150)
    plt.close(fig)

    print(f"\nAll plots + block_size_results.csv saved to: {OUTPUT_DIR}/")
    print("Per-class F1 breakdown (all 5 families, per block size) is in block_size_results.csv — "
          "useful as an appendix table.")