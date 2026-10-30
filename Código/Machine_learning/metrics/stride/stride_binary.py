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
BLOCK_SIZE = 200
STRIDE_RATIOS = [0.1, 0.25, 0.5, 0.75]
STRIDE_DIR = "../stride_experiments"
FILENAME_PATTERN = "features_test_ids_final_sequential_{block_size}_stride{stride}_no_pos.csv"

SUBSAMPLED_RATIOS = [0.1, 0.25]

LABEL_COL = "label"
DOC_ID_COL = "doc_id"
OUTPUT_DIR = "stride_eval_binary_output"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_filename(block_size, stride_ratio):
    stride = int(block_size * stride_ratio)
    return os.path.join(STRIDE_DIR, FILENAME_PATTERN.format(block_size=block_size, stride=stride))


def evaluate_stride(model, filename, stride_ratio):
    df_test = pd.read_csv(filename)

    drop_cols = [LABEL_COL]
    has_doc_id = DOC_ID_COL in df_test.columns
    if has_doc_id:
        drop_cols.append(DOC_ID_COL)

    X_test = df_test.drop(columns=drop_cols)
    y_test = df_test[LABEL_COL]

    n_docs = df_test[DOC_ID_COL].nunique() if has_doc_id else None
    n_blocks = len(df_test)
    avg_blocks_per_doc = n_blocks / n_docs if n_docs else None

    print(f"Documents: {n_docs}  |  Blocks: {n_blocks}  |  Avg blocks/doc: {avg_blocks_per_doc:.2f}"
          if n_docs else f"Blocks: {n_blocks}")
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
        "n_docs": n_docs, "n_blocks": n_blocks, "avg_blocks_per_doc": avg_blocks_per_doc,
        "subsampled": stride_ratio in SUBSAMPLED_RATIOS,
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
    print("\n══ TESTING MODEL ACROSS STRIDE RATIOS (block_size fixed at "
          f"{BLOCK_SIZE}) ═════════════════════")

    for stride_ratio in STRIDE_RATIOS:
        filename = get_filename(BLOCK_SIZE, stride_ratio)
        if not os.path.exists(filename):
            print(f"\n[SKIP] {filename} not found")
            continue

        stride = int(BLOCK_SIZE * stride_ratio)
        print(f"\n── STRIDE RATIO: {stride_ratio} (stride={stride}) "
              f"{'[SUBSAMPLED]' if stride_ratio in SUBSAMPLED_RATIOS else '[FULL TEST SET]'} "
              f"─────────────────────")
        result = evaluate_stride(model, filename, stride_ratio)
        result["stride_ratio"] = stride_ratio
        result["stride"] = stride
        summary_results.append(result)

    if not summary_results:
        raise SystemExit("No stride files found — check STRIDE_DIR / FILENAME_PATTERN.")

    df_results = pd.DataFrame(summary_results).sort_values("stride_ratio")
    df_results.to_csv(os.path.join(OUTPUT_DIR, "stride_results.csv"), index=False)

    print("\n══ FINAL SUMMARY ══════════════════════════════════════")
    print(df_results[["stride_ratio", "stride", "n_docs", "n_blocks", "avg_blocks_per_doc",
                       "subsampled", "block_f1", "doc_f1", "block_acc", "doc_acc"]].to_string(index=False))

    #F1
    plt.figure()
    plt.plot(df_results["stride_ratio"], df_results["block_f1"], marker='o', label="Block F1")
    plt.plot(df_results["stride_ratio"], df_results["doc_f1"], marker='o', linestyle='--', label="Doc F1")
    plt.xlabel("Stride Ratio (stride / block_size)")
    plt.ylabel("F1 Score")
    plt.title(f"F1 vs Stride Ratio (block_size={BLOCK_SIZE})")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "f1_vs_stride_ratio.png"), dpi=150)
    plt.close()

    #Accuracy
    plt.figure()
    plt.plot(df_results["stride_ratio"], df_results["block_acc"], marker='o', label="Block Acc")
    plt.plot(df_results["stride_ratio"], df_results["doc_acc"], marker='o', linestyle='--', label="Doc Acc")
    plt.xlabel("Stride Ratio (stride / block_size)")
    plt.ylabel("Accuracy")
    plt.title(f"Accuracy vs Stride Ratio (block_size={BLOCK_SIZE})")
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_vs_stride_ratio.png"), dpi=150)
    plt.close()

    #Per-class F1
    x = np.arange(len(df_results["stride_ratio"]))
    width = 0.2

    plt.figure(figsize=(9, 5))
    plt.bar(x - 1.5 * width, df_results["human_f1_block"], width, label="Human (Block)")
    plt.bar(x - 0.5 * width, df_results["ai_f1_block"], width, label="AI (Block)")
    plt.bar(x + 0.5 * width, df_results["human_f1_doc"], width, label="Human (Doc)")
    plt.bar(x + 1.5 * width, df_results["ai_f1_doc"], width, label="AI (Doc)")
    plt.xticks(x, df_results["stride_ratio"])
    plt.xlabel("Stride Ratio")
    plt.ylabel("F1 Score")
    plt.title("Per-class F1 Comparison")
    plt.legend()
    plt.grid(axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "per_class_f1.png"), dpi=150)
    plt.close()

    #Avg blocks per document
    plt.figure()
    plt.plot(df_results["stride_ratio"], df_results["avg_blocks_per_doc"], marker='o', color="darkorange")
    plt.xlabel("Stride Ratio (stride / block_size)")
    plt.ylabel("Avg Blocks per Document")
    plt.title("Block Overlap vs Stride Ratio")
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "avg_blocks_per_doc_vs_stride_ratio.png"), dpi=150)
    plt.close()

    #Error rate
    plt.figure()
    plt.plot(df_results["stride_ratio"], df_results["error_rate"], marker='o')
    plt.xlabel("Stride Ratio (stride / block_size)")
    plt.ylabel("Error Rate")
    plt.title("Error Rate vs Stride Ratio")
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_DIR, "error_rate_vs_stride_ratio.png"), dpi=150)
    plt.close()

    print(f"\nAll plots + stride_results.csv saved to: {OUTPUT_DIR}/")
    if df_results["subsampled"].any():
        print("\nNOTE: stride ratios marked [SUBSAMPLED] used fewer test documents than "
              "the [FULL TEST SET] ratios (see n_docs column). Mention this explicitly "
              "in your results text so the trend isn't misread as purely a stride effect.")