import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
from collections import Counter

MODEL_PATH = "../../Binary_model/binary_models_hyperparam_tuning_final/model_MLP.joblib"
BLOCK_SIZES = [50, 100, 200, 500, 1000]
BLOCK_DIR = "blocks_binary"
FILENAME_PATTERN = "features_test_ids_final_{size}_no_pos.csv"
FULL_TEXT_FILENAME = "features_test_full_no_pos.csv"
FULL_TEXT_SIZE = 1000

LABEL_COL = "label"
DOC_ID_COL = "doc_id"
OUTPUT_DIR = "block_eval_binary_output"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_filename(size):
    if size == FULL_TEXT_SIZE:
        return os.path.join(BLOCK_DIR, FULL_TEXT_FILENAME)
    return os.path.join(BLOCK_DIR, FILENAME_PATTERN.format(size=size))


def evaluate_block_size(model, filename):
    df_test = pd.read_csv(filename)

    drop_cols = [LABEL_COL]
    has_doc_id = DOC_ID_COL in df_test.columns
    if has_doc_id:
        drop_cols.append(DOC_ID_COL)

    X_test = df_test.drop(columns=drop_cols)
    y_test = df_test[LABEL_COL]

    print("Label distribution:", Counter(y_test))

    y_pred = model.predict(X_test)
    block_f1 = f1_score(y_test, y_pred)
    block_acc = accuracy_score(y_test, y_pred)
    report_block = classification_report(y_test, y_pred, output_dict=True)
    human_f1_block = report_block["0"]["f1-score"]
    ai_f1_block = report_block["1"]["f1-score"]
    cm_block = confusion_matrix(y_test, y_pred)

    print(f"\nBlock-level — F1: {block_f1:.4f} | Acc: {block_acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Human", "AI"]))
    print("Confusion Matrix:\n", cm_block)

    if has_doc_id:
        df_test = df_test.copy()
        df_test["pred"] = y_pred

        y_true_doc, y_pred_doc = [], []
        for doc_id, group in df_test.groupby(DOC_ID_COL):
            y_true_doc.append(group[LABEL_COL].iloc[0])
            y_pred_doc.append(Counter(group["pred"]).most_common(1)[0][0])

        doc_f1 = f1_score(y_true_doc, y_pred_doc)
        doc_acc = accuracy_score(y_true_doc, y_pred_doc)
        report_doc = classification_report(y_true_doc, y_pred_doc, output_dict=True)
        human_f1_doc = report_doc["0"]["f1-score"]
        ai_f1_doc = report_doc["1"]["f1-score"]
        cm_doc = confusion_matrix(y_true_doc, y_pred_doc)

        print(f"\nDocument-level — F1: {doc_f1:.4f} | Acc: {doc_acc:.4f}")
        print(classification_report(y_true_doc, y_pred_doc, target_names=["Human", "AI"]))
        print("Confusion Matrix:\n", cm_doc)
    else:
        doc_f1 = doc_acc = human_f1_doc = ai_f1_doc = None

    errors = int(np.sum(y_test != y_pred))
    error_rate = errors / len(y_test)
    print(f"\nErrors: {errors}/{len(y_test)} ({error_rate:.2%})")

    return {
        "block_f1": block_f1, "block_acc": block_acc,
        "doc_f1": doc_f1, "doc_acc": doc_acc,
        "human_f1_block": human_f1_block, "ai_f1_block": ai_f1_block,
        "human_f1_doc": human_f1_doc, "ai_f1_doc": ai_f1_doc,
        "error_rate": error_rate,
    }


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
        result = evaluate_block_size(model, filename)
        result["size"] = size
        summary_results.append(result)

    if not summary_results:
        raise SystemExit("No block-size files found — check BLOCK_DIR / FILENAME_PATTERN.")

    df_results = pd.DataFrame(summary_results)
    df_results.to_csv(os.path.join(OUTPUT_DIR, "block_size_results.csv"), index=False)

    print("\n══ FINAL SUMMARY ══════════════════════════════════════")
    print(df_results)

    #F1
    plt.figure()
    plt.plot(df_results["size"], df_results["block_f1"], marker='o', label="Block F1")
    plt.plot(df_results["size"], df_results["doc_f1"], marker='o', linestyle='--', label="Doc F1")
    plt.xlabel("Block Size (words)")
    plt.ylabel("F1 Score")
    plt.title("F1 vs Block Size")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "f1_vs_block_size.png"), dpi=150)
    plt.close()

    #Accuracy
    plt.figure()
    plt.plot(df_results["size"], df_results["block_acc"], marker='o', label="Block Acc")
    plt.plot(df_results["size"], df_results["doc_acc"], marker='o', linestyle='--', label="Doc Acc")
    plt.xlabel("Block Size (words)")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Block Size")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_vs_block_size.png"), dpi=150)
    plt.close()

    #Per-class F1
    x = np.arange(len(df_results["size"]))
    width = 0.2

    plt.figure(figsize=(9, 5))
    plt.bar(x - 1.5 * width, df_results["human_f1_block"], width, label="Human (Block)")
    plt.bar(x - 0.5 * width, df_results["ai_f1_block"], width, label="AI (Block)")
    plt.bar(x + 0.5 * width, df_results["human_f1_doc"], width, label="Human (Doc)")
    plt.bar(x + 1.5 * width, df_results["ai_f1_doc"], width, label="AI (Doc)")
    plt.xticks(x, df_results["size"])
    plt.xlabel("Block Size (words)")
    plt.ylabel("F1 Score")
    plt.title("Per-class F1 Comparison")
    plt.legend()
    plt.grid(axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "per_class_f1.png"), dpi=150)
    plt.close()

    #Error rate
    plt.figure()
    plt.plot(df_results["size"], df_results["error_rate"], marker='o')
    plt.xlabel("Block Size (words)")
    plt.ylabel("Error Rate")
    plt.title("Error Rate vs Block Size")
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "error_rate.png"), dpi=150)
    plt.close()

    print(f"\nAll plots + block_size_results.csv saved to: {OUTPUT_DIR}/")