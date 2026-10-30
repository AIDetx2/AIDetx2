import os
from collections import Counter

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.ticker as mticker

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

MODEL_PATH = (
    "../../Binary_model/"
    "binary_models_hyperparam_tuning_final/"
    "model_MLP.joblib"
)

SEQUENTIAL_FILE = (
    #"blocks_ai_sequential/"
    "features_test_ids_final_sequential_200_no_pos.csv"
)

OVERLAPPING_FILE = (
    "../blocks/blocks_binary/"
    "features_test_ids_final_200_no_pos.csv"
)

OUTPUT_DIR = "binary_final_window_comparison"

LABEL_COL = "label"
DOC_ID_COL = "doc_id"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def normalize_labels(y):

    if pd.api.types.is_numeric_dtype(y):
        return y.astype(int)

    mapping = {
        "0": 0,
        "1": 1,
        "human": 0,
        "ai": 1,
        "HUMAN": 0,
        "AI": 1,
        "Human": 0,
        "Artificial": 1,
    }

    normalized = []

    for value in y:
        value_str = str(value).strip()

        if value_str in mapping:
            normalized.append(mapping[value_str])
        elif value_str.lower() in mapping:
            normalized.append(mapping[value_str.lower()])
        else:
            raise ValueError(
                f"Unknown binary label: {value!r}. "
                "Please update normalize_labels()."
            )

    return np.array(normalized, dtype=int)


def document_majority_vote(df, y_pred):
    df = df.copy()
    df["_pred"] = y_pred

    y_true_doc = []
    y_pred_doc = []

    for doc_id, group in df.groupby(DOC_ID_COL):

        true_label = group[LABEL_COL].iloc[0]

        predicted_label = Counter(
            group["_pred"]
        ).most_common(1)[0][0]

        y_true_doc.append(true_label)
        y_pred_doc.append(predicted_label)

    return (
        np.array(y_true_doc),
        np.array(y_pred_doc),
    )


def evaluate_configuration(model, filename, strategy_name):

    print("\n" + "=" * 80)
    print(f"Evaluating: {strategy_name}")
    print(f"File: {filename}")
    print("=" * 80)

    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"File not found:\n{filename}\n\n"
            "Check SEQUENTIAL_FILE / OVERLAPPING_FILE."
        )

    df = pd.read_csv(filename)

    if LABEL_COL not in df.columns:
        raise ValueError(
            f"'{LABEL_COL}' column not found in {filename}"
        )

    if DOC_ID_COL not in df.columns:
        raise ValueError(
            f"'{DOC_ID_COL}' column not found in {filename}. "
            "Document-level evaluation requires doc_id."
        )

    n_blocks = len(df)
    n_documents = df[DOC_ID_COL].nunique()

    blocks_per_document = (
        df.groupby(DOC_ID_COL)
        .size()
    )

    avg_blocks_per_document = blocks_per_document.mean()

    print(f"\nNumber of blocks:              {n_blocks:,}")
    print(f"Number of documents:           {n_documents:,}")
    print(
        f"Average blocks/document:       "
        f"{avg_blocks_per_document:.2f}"
    )
    print(
        f"Minimum blocks/document:       "
        f"{blocks_per_document.min()}"
    )
    print(
        f"Maximum blocks/document:       "
        f"{blocks_per_document.max()}"
    )

    drop_cols = [LABEL_COL, DOC_ID_COL]

    feature_cols = [
        col for col in df.columns
        if col not in drop_cols
    ]

    X = df[feature_cols]

    y = normalize_labels(df[LABEL_COL])

    print("\nLabel distribution:")
    print(Counter(y))

    y_pred = model.predict(X)
    y_pred = normalize_labels(y_pred)

    block_accuracy = accuracy_score(y, y_pred)

    block_f1 = f1_score(
        y,
        y_pred,
        average="binary",
        pos_label=1,
    )

    block_macro_f1 = f1_score(
        y,
        y_pred,
        average="macro",
    )

    block_report = classification_report(
        y,
        y_pred,
        output_dict=True,
        zero_division=0,
    )

    human_f1_block = block_report["0"]["f1-score"]
    ai_f1_block = block_report["1"]["f1-score"]

    block_error_rate = np.mean(y != y_pred)

    cm_block = confusion_matrix(
        y,
        y_pred,
        labels=[0, 1],
    )

    print("\n--- BLOCK LEVEL ---")
    print(f"Accuracy:   {block_accuracy:.4f}")
    print(f"F1 (AI):    {block_f1:.4f}")
    print(f"Macro-F1:    {block_macro_f1:.4f}")
    print(f"Human F1:   {human_f1_block:.4f}")
    print(f"AI F1:      {ai_f1_block:.4f}")
    print(f"Error rate: {block_error_rate:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y,
            y_pred,
            target_names=["Human", "AI"],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(cm_block)

    df_doc = df.copy()
    df_doc[LABEL_COL] = y

    y_true_doc, y_pred_doc = document_majority_vote(
        df_doc,
        y_pred,
    )

    doc_accuracy = accuracy_score(
        y_true_doc,
        y_pred_doc,
    )

    doc_f1 = f1_score(
        y_true_doc,
        y_pred_doc,
        average="binary",
        pos_label=1,
    )

    doc_macro_f1 = f1_score(
        y_true_doc,
        y_pred_doc,
        average="macro",
    )

    doc_report = classification_report(
        y_true_doc,
        y_pred_doc,
        output_dict=True,
        zero_division=0,
    )

    human_f1_doc = doc_report["0"]["f1-score"]
    ai_f1_doc = doc_report["1"]["f1-score"]

    doc_error_rate = np.mean(
        y_true_doc != y_pred_doc
    )

    cm_doc = confusion_matrix(
        y_true_doc,
        y_pred_doc,
        labels=[0, 1],
    )

    print("\n--- DOCUMENT LEVEL ---")
    print(f"Accuracy:   {doc_accuracy:.4f}")
    print(f"F1 (AI):    {doc_f1:.4f}")
    print(f"Macro-F1:    {doc_macro_f1:.4f}")
    print(f"Human F1:   {human_f1_doc:.4f}")
    print(f"AI F1:      {ai_f1_doc:.4f}")
    print(f"Error rate: {doc_error_rate:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_true_doc,
            y_pred_doc,
            target_names=["Human", "AI"],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(cm_doc)

    return {
        "strategy": strategy_name,

        "n_blocks": n_blocks,
        "n_documents": n_documents,
        "avg_blocks_per_document": avg_blocks_per_document,
        "min_blocks_per_document": blocks_per_document.min(),
        "max_blocks_per_document": blocks_per_document.max(),

        "block_accuracy": block_accuracy,
        "block_f1": block_f1,
        "block_macro_f1": block_macro_f1,
        "human_f1_block": human_f1_block,
        "ai_f1_block": ai_f1_block,
        "block_error_rate": block_error_rate,

        "doc_accuracy": doc_accuracy,
        "doc_f1": doc_f1,
        "doc_macro_f1": doc_macro_f1,
        "human_f1_doc": human_f1_doc,
        "ai_f1_doc": ai_f1_doc,
        "doc_error_rate": doc_error_rate,

        "cm_block": cm_block,
        "cm_doc": cm_doc,
    }

BLUES = ["#9ecae1", "#4292c6", "#08519c", "#08306b"]
CMAP = LinearSegmentedColormap.from_list(
    "white_to_blue",
    ["#ffffff", "#9ecae1", "#4292c6", "#08519c", "#08306b"],
)

plt.rcParams.update({
    "font.size": 13,
    "axes.labelsize": 14,
    "xtick.labelsize": 13,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
})

def _save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_comparison(df_results):
    strategies = df_results["strategy"].tolist()
    x = np.arange(len(strategies))

    width = 0.20

    plt.figure(figsize=(9, 5))

    plt.bar(
        x - 1.5 * width,
        df_results["block_f1"],
        width,
        label="Block F1",
    )

    plt.bar(
        x - 0.5 * width,
        df_results["block_macro_f1"],
        width,
        label="Block Macro-F1",
    )

    plt.bar(
        x + 0.5 * width,
        df_results["doc_f1"],
        width,
        label="Document F1",
    )

    plt.bar(
        x + 1.5 * width,
        df_results["doc_macro_f1"],
        width,
        label="Document Macro-F1",
    )

    plt.xticks(x, strategies)
    plt.ylabel("F1 Score")
    plt.title("F1 Comparison Between Sliding Window Strategies")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(axis="y")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "f1_comparison.png",
        ),
        dpi=200,
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.bar(
        x - width / 2,
        df_results["block_accuracy"],
        width,
        label="Block Accuracy",
    )

    plt.bar(
        x + width / 2,
        df_results["doc_accuracy"],
        width,
        label="Document Accuracy",
    )

    plt.xticks(x, strategies)
    plt.ylabel("Accuracy")
    plt.title("Accuracy Comparison Between Sliding Window Strategies")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(axis="y")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "accuracy_comparison.png",
        ),
        dpi=200,
    )

    plt.close()

    plt.figure(figsize=(9, 5))

    plt.bar(
        x - 1.5 * width,
        df_results["human_f1_block"],
        width,
        label="Human (Block)",
    )

    plt.bar(
        x - 0.5 * width,
        df_results["ai_f1_block"],
        width,
        label="AI (Block)",
    )

    plt.bar(
        x + 0.5 * width,
        df_results["human_f1_doc"],
        width,
        label="Human (Document)",
    )

    plt.bar(
        x + 1.5 * width,
        df_results["ai_f1_doc"],
        width,
        label="AI (Document)",
    )

    plt.xticks(x, strategies)
    plt.ylabel("F1 Score")
    plt.title("Per-Class F1 Comparison")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(axis="y")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "per_class_f1_comparison.png",
        ),
        dpi=200,
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.bar(
        x - width / 2,
        df_results["block_error_rate"],
        width,
        label="Block Error Rate",
    )

    plt.bar(
        x + width / 2,
        df_results["doc_error_rate"],
        width,
        label="Document Error Rate",
    )

    plt.xticks(x, strategies)
    plt.ylabel("Error Rate")
    plt.title("Error Rate Comparison")
    plt.ylim(0, 1.0)
    plt.legend()
    plt.grid(axis="y")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "error_rate_comparison.png",
        ),
        dpi=200,
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        x,
        df_results["n_blocks"],
        width=0.5,
    )

    plt.xticks(x, strategies)
    plt.ylabel("Number of Blocks")
    plt.title("Number of Generated Blocks")

    for bar, value in zip(
        bars,
        df_results["n_blocks"],
    ):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(value):,}",
            ha="center",
            va="bottom",
        )

    plt.grid(axis="y")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "number_of_blocks.png",
        ),
        dpi=200,
    )

    plt.close()

def plot_confusion_matrices(results):
    class_names = ["Human", "AI"]

    for level, filename in [
        ("cm_block", "confusion_matrix_block"),
        ("cm_doc", "confusion_matrix_document"),
    ]:
        fig, axes = plt.subplots(
            1, len(results),
            figsize=(5.5 * len(results), 5),
            constrained_layout=True,
        )
        if len(results) == 1:
            axes = [axes]

        for ax, result in zip(axes, results):
            counts = result[level].astype(float)
            norm = counts / counts.sum(axis=1, keepdims=True)

            im = ax.imshow(norm, cmap=CMAP, vmin=0, vmax=1,
                           interpolation="nearest", aspect="auto")

            ax.set_title(result["strategy"], fontsize=15, pad=10)
            ax.set_xlabel("Predicted label", fontsize=14)
            ax.set_ylabel("True label", fontsize=14)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(class_names, fontsize=13)
            ax.set_yticklabels(class_names, fontsize=13)

            for i in range(2):
                for j in range(2):
                    color = "white" if norm[i, j] > 0.5 else "black"
                    ax.text(j, i - 0.08, f"{norm[i, j] * 100:.1f}%",
                            ha="center", va="center",
                            fontsize=16, fontweight="bold", color=color)
                    ax.text(j, i + 0.16, f"({int(counts[i, j]):,})",
                            ha="center", va="center",
                            fontsize=12, color=color)

            ax.set_xticks(np.arange(3) - 0.5, minor=True)
            ax.set_yticks(np.arange(3) - 0.5, minor=True)
            ax.grid(which="minor", color="white", linewidth=1.5)
            ax.tick_params(which="minor", bottom=False, left=False)

        cbar = fig.colorbar(im, ax=axes, fraction=0.046, pad=0.03)
        cbar.set_label("Proportion", fontsize=14)
        cbar.ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))

        _save(fig, filename)

if __name__ == "__main__":

    print("=" * 80)
    print("SLIDING WINDOW STRATEGY COMPARISON")
    print("=" * 80)

    print(f"\nLoading model:")
    print(MODEL_PATH)

    model = joblib.load(MODEL_PATH)

    sequential_result = evaluate_configuration(
        model,
        SEQUENTIAL_FILE,
        "Sequential",
    )

    overlapping_result = evaluate_configuration(
        model,
        OVERLAPPING_FILE,
        "50% Overlap",
    )

    results = [
        sequential_result,
        overlapping_result,
    ]

    csv_results = []

    for result in results:

        row = {
            key: value
            for key, value in result.items()
            if key not in ["cm_block", "cm_doc"]
        }

        csv_results.append(row)

    df_results = pd.DataFrame(csv_results)

    output_csv = os.path.join(
        OUTPUT_DIR,
        "comparison_results.csv",
    )

    df_results.to_csv(
        output_csv,
        index=False,
    )

    print("\n" + "=" * 80)
    print("FINAL COMPARISON")
    print("=" * 80)

    display_columns = [
        "strategy",
        "n_blocks",
        "n_documents",
        "avg_blocks_per_document",
        "block_accuracy",
        "block_f1",
        "block_macro_f1",
        "human_f1_block",
        "ai_f1_block",
        "block_error_rate",
        "doc_accuracy",
        "doc_f1",
        "doc_macro_f1",
        "human_f1_doc",
        "ai_f1_doc",
        "doc_error_rate",
    ]

    print(
        df_results[display_columns].to_string(
            index=False
        )
    )

    seq = sequential_result
    overlap = overlapping_result

    print("\n" + "=" * 80)
    print("EFFECT OF OVERLAPPING WINDOWS")
    print("=" * 80)

    print(
        f"\nBlock count:"
        f" {seq['n_blocks']:,} -> "
        f"{overlap['n_blocks']:,}"
    )

    print(
        f"Block F1:"
        f" {seq['block_f1']:.4f} -> "
        f"{overlap['block_f1']:.4f} "
        f"(Δ {overlap['block_f1'] - seq['block_f1']:+.4f})"
    )

    print(
        f"Block Accuracy:"
        f" {seq['block_accuracy']:.4f} -> "
        f"{overlap['block_accuracy']:.4f} "
        f"(Δ {overlap['block_accuracy'] - seq['block_accuracy']:+.4f})"
    )

    print(
        f"Document F1:"
        f" {seq['doc_f1']:.4f} -> "
        f"{overlap['doc_f1']:.4f} "
        f"(Δ {overlap['doc_f1'] - seq['doc_f1']:+.4f})"
    )

    print(
        f"Document Accuracy:"
        f" {seq['doc_accuracy']:.4f} -> "
        f"{overlap['doc_accuracy']:.4f} "
        f"(Δ {overlap['doc_accuracy'] - seq['doc_accuracy']:+.4f})"
    )

    print(
        f"Block Error Rate:"
        f" {seq['block_error_rate']:.4f} -> "
        f"{overlap['block_error_rate']:.4f} "
        f"(Δ {overlap['block_error_rate'] - seq['block_error_rate']:+.4f})"
    )

    plot_comparison(df_results)

    plot_confusion_matrices(results)

    print("\n" + "=" * 80)
    print("OUTPUT")
    print("=" * 80)

    print(f"\nResults saved to:")
    print(OUTPUT_DIR)

    print("\nGenerated files:")
    print("  comparison_results.csv")
    print("  f1_comparison.png")
    print("  accuracy_comparison.png")
    print("  per_class_f1_comparison.png")
    print("  error_rate_comparison.png")
    print("  number_of_blocks.png")
    print("  confusion_matrix_block.png")
    print("  confusion_matrix_document.png")