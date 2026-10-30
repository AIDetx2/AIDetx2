import os
from collections import Counter

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.ticker as mticker

MODEL_PATH = (
    "../../AI_model/"
    "ai_model_hyperparam_tuning_final/"
    "model_MLP.joblib"
)

SEQUENTIAL_FILE = (
    "blocks_ai_sequential/"
    "features_test_ai_200_200_no_pos.csv"
)

OVERLAPPING_FILE = (
    "../blocks/blocks_ai_comparison_final_nemo/"
    "features_test_ai_200_100.csv"
)

LABEL_COL = "label"
DOC_ID_COL = "doc_id"

OUTPUT_DIR = "multiclass_results_final"

os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_NAMES = {
    0: "deepseek",
    1: "gpt_oss",
    2: "llama",
    3: "mistral7b",
    4: "mistral_nemo",
}

NAME_TO_LABEL = {
    name: label
    for label, name in LABEL_NAMES.items()
}

def convert_labels(y):
    y = pd.Series(y)

    converted = []

    for value in y:

        if isinstance(value, (int, np.integer)):
            converted.append(int(value))
            continue

        if isinstance(value, (float, np.floating)):
            if float(value).is_integer():
                converted.append(int(value))
                continue

        value_str = str(value).strip()

        if value_str.isdigit():
            converted.append(int(value_str))
            continue

        if value_str in NAME_TO_LABEL:
            converted.append(NAME_TO_LABEL[value_str])
            continue

        value_lower = value_str.lower()

        found = None

        for name, label in NAME_TO_LABEL.items():

            if value_lower == name.lower():
                found = label
                break

        if found is not None:
            converted.append(found)
            continue

        raise ValueError(
            f"Unknown label encountered: {value!r}\n"
            f"Expected labels: {list(NAME_TO_LABEL.keys())}"
        )

    converted = np.asarray(converted, dtype=int)

    invalid = sorted(
        set(converted) - set(LABEL_NAMES.keys())
    )

    if invalid:
        raise ValueError(
            f"Invalid labels found: {invalid}\n"
            f"Expected labels: {sorted(LABEL_NAMES.keys())}"
        )

    return converted

def document_majority_vote(df, y_pred):
    df = df.copy()

    df["_true_label"] = convert_labels(
        df[LABEL_COL]
    )

    df["_pred"] = y_pred

    y_true_doc = []
    y_pred_doc = []

    for doc_id, group in df.groupby(DOC_ID_COL):

        true_label = int(
            group["_true_label"].iloc[0]
        )

        predicted_label = Counter(
            group["_pred"]
        ).most_common(1)[0][0]

        y_true_doc.append(true_label)
        y_pred_doc.append(int(predicted_label))

    return (
        np.asarray(y_true_doc, dtype=int),
        np.asarray(y_pred_doc, dtype=int),
    )

def evaluate_strategy(
    model,
    filename,
    strategy_name,
):
    print("\n")
    print("=" * 90)
    print(f"STRATEGY: {strategy_name}")
    print("=" * 90)

    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"\nFile not found:\n{filename}\n\n"
            "Update SEQUENTIAL_FILE / OVERLAPPING_FILE."
        )

    df = pd.read_csv(filename)

    if LABEL_COL not in df.columns:
        raise ValueError(
            f"'{LABEL_COL}' column not found in {filename}"
        )

    if DOC_ID_COL not in df.columns:
        raise ValueError(
            f"'{DOC_ID_COL}' column not found in {filename}"
        )

    n_blocks = len(df)

    n_documents = df[DOC_ID_COL].nunique()

    blocks_per_document = (
        df.groupby(DOC_ID_COL)
        .size()
    )

    avg_blocks_per_document = (
        blocks_per_document.mean()
    )

    min_blocks_per_document = (
        blocks_per_document.min()
    )

    max_blocks_per_document = (
        blocks_per_document.max()
    )

    print("\nDataset statistics")
    print("-" * 50)
    print(f"Number of blocks:          {n_blocks:,}")
    print(f"Number of documents:       {n_documents:,}")
    print(
        f"Average blocks/document:   "
        f"{avg_blocks_per_document:.2f}"
    )
    print(
        f"Minimum blocks/document:   "
        f"{min_blocks_per_document}"
    )
    print(
        f"Maximum blocks/document:   "
        f"{max_blocks_per_document}"
    )

    X_test = df.drop(
        columns=[
            LABEL_COL,
            DOC_ID_COL,
        ]
    )

    y_test = convert_labels(
        df[LABEL_COL]
    )

    all_labels = sorted(
        LABEL_NAMES.keys()
    )

    target_names = [
        LABEL_NAMES[label]
        for label in all_labels
    ]

    print("\nTrue label distribution:")
    print(
        Counter(y_test)
    )

    print("\nRunning model predictions...")

    y_pred = model.predict(X_test)

    y_pred = np.asarray(
        y_pred
    ).astype(int)

    invalid_predictions = sorted(
        set(y_pred) - set(all_labels)
    )

    if invalid_predictions:
        raise ValueError(
            f"Model produced invalid labels: "
            f"{invalid_predictions}"
        )

    print("Predicted label distribution:")
    print(
        Counter(y_pred)
    )

    block_accuracy = accuracy_score(
        y_test,
        y_pred,
    )

    block_macro_f1 = f1_score(
        y_test,
        y_pred,
        labels=all_labels,
        average="macro",
        zero_division=0,
    )

    block_weighted_f1 = f1_score(
        y_test,
        y_pred,
        labels=all_labels,
        average="weighted",
        zero_division=0,
    )

    block_error_rate = np.mean(
        y_test != y_pred
    )

    block_report = classification_report(
        y_test,
        y_pred,
        labels=all_labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    block_per_class_f1 = {
        f"block_f1_{name}":
        block_report[name]["f1-score"]
        for name in target_names
    }

    cm_block = confusion_matrix(
        y_test,
        y_pred,
        labels=all_labels,
    )

    print("\n" + "-" * 50)
    print("BLOCK LEVEL")
    print("-" * 50)

    print(
        f"Accuracy:       {block_accuracy:.4f}"
    )

    print(
        f"Macro-F1:       {block_macro_f1:.4f}"
    )

    print(
        f"Weighted-F1:    {block_weighted_f1:.4f}"
    )

    print(
        f"Error rate:     {block_error_rate:.4f}"
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=all_labels,
            target_names=target_names,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(cm_block)

    y_true_doc, y_pred_doc = document_majority_vote(
        df,
        y_pred,
    )

    doc_accuracy = accuracy_score(
        y_true_doc,
        y_pred_doc,
    )

    doc_macro_f1 = f1_score(
        y_true_doc,
        y_pred_doc,
        labels=all_labels,
        average="macro",
        zero_division=0,
    )

    doc_weighted_f1 = f1_score(
        y_true_doc,
        y_pred_doc,
        labels=all_labels,
        average="weighted",
        zero_division=0,
    )

    doc_error_rate = np.mean(
        y_true_doc != y_pred_doc
    )

    doc_report = classification_report(
        y_true_doc,
        y_pred_doc,
        labels=all_labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    doc_per_class_f1 = {
        f"doc_f1_{name}":
        doc_report[name]["f1-score"]
        for name in target_names
    }

    cm_doc = confusion_matrix(
        y_true_doc,
        y_pred_doc,
        labels=all_labels,
    )

    print("\n" + "-" * 50)
    print("DOCUMENT LEVEL")
    print("-" * 50)

    print(
        f"Accuracy:       {doc_accuracy:.4f}"
    )

    print(
        f"Macro-F1:       {doc_macro_f1:.4f}"
    )

    print(
        f"Weighted-F1:    {doc_weighted_f1:.4f}"
    )

    print(
        f"Error rate:     {doc_error_rate:.4f}"
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_true_doc,
            y_pred_doc,
            labels=all_labels,
            target_names=target_names,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(cm_doc)

    result = {
        "strategy": strategy_name,

        "n_blocks": n_blocks,
        "n_documents": n_documents,
        "avg_blocks_per_document":
            avg_blocks_per_document,
        "min_blocks_per_document":
            min_blocks_per_document,
        "max_blocks_per_document":
            max_blocks_per_document,

        "block_accuracy":
            block_accuracy,
        "block_macro_f1":
            block_macro_f1,
        "block_weighted_f1":
            block_weighted_f1,
        "block_error_rate":
            block_error_rate,

        "doc_accuracy":
            doc_accuracy,
        "doc_macro_f1":
            doc_macro_f1,
        "doc_weighted_f1":
            doc_weighted_f1,
        "doc_error_rate":
            doc_error_rate,

        "cm_block":
            cm_block,
        "cm_doc":
            cm_doc,
    }

    result.update(
        block_per_class_f1
    )

    result.update(
        doc_per_class_f1
    )

    return result

def plot_f1_comparison(df):
    strategies = df["strategy"].tolist()

    x = np.arange(
        len(strategies)
    )

    width = 0.20

    plt.figure(
        figsize=(9, 5)
    )

    plt.bar(
        x - 1.5 * width,
        df["block_macro_f1"],
        width,
        label="Block Macro-F1",
    )

    plt.bar(
        x - 0.5 * width,
        df["block_weighted_f1"],
        width,
        label="Block Weighted-F1",
    )

    plt.bar(
        x + 0.5 * width,
        df["doc_macro_f1"],
        width,
        label="Document Macro-F1",
    )

    plt.bar(
        x + 1.5 * width,
        df["doc_weighted_f1"],
        width,
        label="Document Weighted-F1",
    )

    plt.xticks(
        x,
        strategies,
    )

    plt.ylabel("F1 Score")

    plt.xlabel("Sliding Window Strategy")

    plt.title(
        "Multiclass F1 Comparison"
    )

    plt.ylim(
        0,
        1.05,
    )

    plt.legend()

    plt.grid(
        axis="y"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "f1_comparison.png",
        ),
        dpi=200,
    )

    plt.close()

def plot_accuracy_comparison(df):

    strategies = df["strategy"].tolist()

    x = np.arange(
        len(strategies)
    )

    width = 0.30

    plt.figure(
        figsize=(8, 5)
    )

    plt.bar(
        x - width / 2,
        df["block_accuracy"],
        width,
        label="Block Accuracy",
    )

    plt.bar(
        x + width / 2,
        df["doc_accuracy"],
        width,
        label="Document Accuracy",
    )

    plt.xticks(
        x,
        strategies,
    )

    plt.ylabel("Accuracy")

    plt.xlabel("Sliding Window Strategy")

    plt.title(
        "Multiclass Accuracy Comparison"
    )

    plt.ylim(
        0,
        1.05,
    )

    plt.legend()

    plt.grid(
        axis="y"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "accuracy_comparison.png",
        ),
        dpi=200,
    )

    plt.close()

def plot_per_class_f1(df):

    strategies = df["strategy"].tolist()

    x = np.arange(
        len(strategies)
    )

    n_classes = len(
        LABEL_NAMES
    )

    width = 0.35 / n_classes

    plt.figure(
        figsize=(11, 6)
    )

    for i, class_id in enumerate(
        sorted(LABEL_NAMES.keys())
    ):

        class_name = LABEL_NAMES[class_id]

        values = df[
            f"block_f1_{class_name}"
        ]

        plt.bar(
            x + (i - (n_classes - 1) / 2) * width,
            values,
            width,
            label=class_name,
        )

    plt.xticks(
        x,
        strategies,
    )

    plt.ylabel("F1 Score")

    plt.xlabel(
        "Sliding Window Strategy"
    )

    plt.title(
        "Per-Class F1 — Block Level"
    )

    plt.ylim(
        0,
        1.05,
    )

    plt.legend(
        title="Generator"
    )

    plt.grid(
        axis="y"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "per_class_f1_block.png",
        ),
        dpi=200,
    )

    plt.close()

    plt.figure(
        figsize=(11, 6)
    )

    for i, class_id in enumerate(
        sorted(LABEL_NAMES.keys())
    ):

        class_name = LABEL_NAMES[class_id]

        values = df[
            f"doc_f1_{class_name}"
        ]

        plt.bar(
            x + (i - (n_classes - 1) / 2) * width,
            values,
            width,
            label=class_name,
        )

    plt.xticks(
        x,
        strategies,
    )

    plt.ylabel("F1 Score")

    plt.xlabel(
        "Sliding Window Strategy"
    )

    plt.title(
        "Per-Class F1 — Document Level"
    )

    plt.ylim(
        0,
        1.05,
    )

    plt.legend(
        title="Generator"
    )

    plt.grid(
        axis="y"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "per_class_f1_document.png",
        ),
        dpi=200,
    )

    plt.close()

def plot_error_rate(df):

    strategies = df["strategy"].tolist()

    x = np.arange(
        len(strategies)
    )

    width = 0.30

    plt.figure(
        figsize=(8, 5)
    )

    plt.bar(
        x - width / 2,
        df["block_error_rate"],
        width,
        label="Block Error Rate",
    )

    plt.bar(
        x + width / 2,
        df["doc_error_rate"],
        width,
        label="Document Error Rate",
    )

    plt.xticks(
        x,
        strategies,
    )

    plt.ylabel("Error Rate")

    plt.xlabel(
        "Sliding Window Strategy"
    )

    plt.title(
        "Multiclass Error Rate Comparison"
    )

    plt.ylim(
        0,
        1.0,
    )

    plt.legend()

    plt.grid(
        axis="y"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "error_rate_comparison.png",
        ),
        dpi=200,
    )

    plt.close()

def plot_number_of_blocks(df):

    strategies = df["strategy"].tolist()

    x = np.arange(
        len(strategies)
    )

    plt.figure(
        figsize=(8, 5)
    )

    bars = plt.bar(
        x,
        df["n_blocks"],
        width=0.5,
    )

    plt.xticks(
        x,
        strategies,
    )

    plt.ylabel(
        "Number of Blocks"
    )

    plt.xlabel(
        "Sliding Window Strategy"
    )

    plt.title(
        "Number of Generated Blocks"
    )

    for bar, value in zip(
        bars,
        df["n_blocks"],
    ):

        plt.text(
            bar.get_x()
            + bar.get_width() / 2,
            bar.get_height(),
            f"{int(value):,}",
            ha="center",
            va="bottom",
        )

    plt.grid(
        axis="y"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "number_of_blocks.png",
        ),
        dpi=200,
    )

    plt.close()

CMAP = LinearSegmentedColormap.from_list(
    "white_to_blue",
    ["#ffffff", "#9ecae1", "#4292c6", "#08519c", "#08306b"],
)

BLUES_2 = ["#4292c6", "#08306b"]
BLUES_4 = ["#9ecae1", "#4292c6", "#08519c", "#08306b"]
BLUES_5 = ["#bdd7e7", "#6baed6", "#3182bd", "#08519c", "#08306b"]

DISPLAY_NAMES = {
    "deepseek": "DeepSeek",
    "gpt_oss": "GPT-OSS",
    "llama": "LLaMA",
    "mistral7b": "Mistral-7B",
    "mistral_nemo": "Mistral-Nemo",
}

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
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)

def plot_confusion_matrices(results):
    labels = sorted(LABEL_NAMES.keys())
    names = [DISPLAY_NAMES.get(LABEL_NAMES[l], LABEL_NAMES[l]) for l in labels]
    n = len(names)

    for level, filename in [
        ("cm_block", "confusion_matrix_block"),
        ("cm_doc", "confusion_matrix_document"),
    ]:
        fig, axes = plt.subplots(
            1, len(results),
            figsize=(8 * len(results), 7),
            constrained_layout=True,
        )
        if len(results) == 1:
            axes = [axes]

        for ax, result in zip(axes, results):
            counts = result[level].astype(float)
            row_sums = np.maximum(counts.sum(axis=1, keepdims=True), 1)
            norm = counts / row_sums

            im = ax.imshow(
                norm, cmap=CMAP, vmin=0, vmax=1,
                interpolation="nearest", aspect="auto",
            )

            ax.set_title(result["strategy"], fontsize=16, pad=10)
            ax.set_xlabel("Predicted label", fontsize=14)
            ax.set_ylabel("True label", fontsize=14)

            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(names, fontsize=12)
            ax.set_yticklabels(names, fontsize=12)
            plt.setp(
                ax.get_xticklabels(),
                rotation=45, ha="right", rotation_mode="anchor",
            )

            for i in range(n):
                for j in range(n):
                    color = "white" if norm[i, j] > 0.5 else "black"
                    ax.text(
                        j, i - 0.08, f"{norm[i, j] * 100:.1f}%",
                        ha="center", va="center",
                        fontsize=13, fontweight="bold", color=color,
                    )
                    ax.text(
                        j, i + 0.18, f"({int(counts[i, j]):,})",
                        ha="center", va="center",
                        fontsize=10, color=color,
                    )

            ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
            ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
            ax.grid(which="minor", color="white", linewidth=1.5)
            ax.tick_params(which="minor", bottom=False, left=False)

        cbar = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
        cbar.set_label("Proportion", fontsize=14)
        cbar.ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))

        _save(fig, filename)

if __name__ == "__main__":

    print("=" * 90)
    print("MULTICLASS SLIDING WINDOW STRATEGY COMPARISON")
    print("=" * 90)

    print(
        f"\nLoading model from:\n{MODEL_PATH}"
    )

    model = joblib.load(
        MODEL_PATH
    )

    sequential_result = evaluate_strategy(
        model=model,
        filename=SEQUENTIAL_FILE,
        strategy_name="Sequential",
    )

    overlapping_result = evaluate_strategy(
        model=model,
        filename=OVERLAPPING_FILE,
        strategy_name="50% Overlap",
    )

    results = [
        sequential_result,
        overlapping_result,
    ]

    csv_rows = []

    for result in results:

        row = {
            key: value
            for key, value in result.items()
            if key not in [
                "cm_block",
                "cm_doc",
            ]
        }

        csv_rows.append(
            row
        )

    df_results = pd.DataFrame(
        csv_rows
    )

    comparison_csv = os.path.join(
        OUTPUT_DIR,
        "comparison_results.csv",
    )

    df_results.to_csv(
        comparison_csv,
        index=False,
    )

    per_class_rows = []

    for result in results:

        for class_id in sorted(
            LABEL_NAMES.keys()
        ):

            class_name = LABEL_NAMES[
                class_id
            ]

            per_class_rows.append(
                {
                    "strategy":
                        result["strategy"],

                    "class":
                        class_name,

                    "block_f1":
                        result[
                            f"block_f1_{class_name}"
                        ],

                    "document_f1":
                        result[
                            f"doc_f1_{class_name}"
                        ],
                }
            )

    df_per_class = pd.DataFrame(
        per_class_rows
    )

    per_class_csv = os.path.join(
        OUTPUT_DIR,
        "per_class_f1_results.csv",
    )

    df_per_class.to_csv(
        per_class_csv,
        index=False,
    )

    print("\n")
    print("=" * 90)
    print("FINAL COMPARISON")
    print("=" * 90)

    summary_columns = [
        "strategy",
        "n_blocks",
        "n_documents",
        "avg_blocks_per_document",
        "block_accuracy",
        "block_macro_f1",
        "block_weighted_f1",
        "doc_accuracy",
        "doc_macro_f1",
        "doc_weighted_f1",
        "block_error_rate",
        "doc_error_rate",
    ]

    print(
        df_results[
            summary_columns
        ].to_string(
            index=False
        )
    )

    seq = sequential_result
    overlap = overlapping_result

    print("\n")
    print("=" * 90)
    print("EFFECT OF 50% OVERLAP")
    print("=" * 90)

    print(
        f"\nNumber of blocks:"
        f" {seq['n_blocks']:,}"
        f" -> {overlap['n_blocks']:,}"
    )

    if seq["n_blocks"] > 0:

        block_increase = (
            overlap["n_blocks"]
            / seq["n_blocks"]
            - 1
        ) * 100

        print(
            f"Block increase:"
            f" {block_increase:+.2f}%"
        )

    print(
        f"\nBlock Macro-F1:"
        f" {seq['block_macro_f1']:.4f}"
        f" -> {overlap['block_macro_f1']:.4f}"
        f" "
        f"(Δ "
        f"{overlap['block_macro_f1'] - seq['block_macro_f1']:+.4f})"
    )

    print(
        f"Block Accuracy:"
        f" {seq['block_accuracy']:.4f}"
        f" -> {overlap['block_accuracy']:.4f}"
        f" "
        f"(Δ "
        f"{overlap['block_accuracy'] - seq['block_accuracy']:+.4f})"
    )

    print(
        f"Document Macro-F1:"
        f" {seq['doc_macro_f1']:.4f}"
        f" -> {overlap['doc_macro_f1']:.4f}"
        f" "
        f"(Δ "
        f"{overlap['doc_macro_f1'] - seq['doc_macro_f1']:+.4f})"
    )

    print(
        f"Document Accuracy:"
        f" {seq['doc_accuracy']:.4f}"
        f" -> {overlap['doc_accuracy']:.4f}"
        f" "
        f"(Δ "
        f"{overlap['doc_accuracy'] - seq['doc_accuracy']:+.4f})"
    )

    print(
        f"Block Error Rate:"
        f" {seq['block_error_rate']:.4f}"
        f" -> {overlap['block_error_rate']:.4f}"
        f" "
        f"(Δ "
        f"{overlap['block_error_rate'] - seq['block_error_rate']:+.4f})"
    )

    print(
        f"Document Error Rate:"
        f" {seq['doc_error_rate']:.4f}"
        f" -> {overlap['doc_error_rate']:.4f}"
        f" "
        f"(Δ "
        f"{overlap['doc_error_rate'] - seq['doc_error_rate']:+.4f})"
    )

    print("\nGenerating figures...")

    plot_f1_comparison(
        df_results
    )

    plot_accuracy_comparison(
        df_results
    )

    plot_per_class_f1(
        df_results
    )

    plot_error_rate(
        df_results
    )

    plot_number_of_blocks(
        df_results
    )

    plot_confusion_matrices(
        results
    )

    print("\n")
    print("=" * 90)
    print("DONE")
    print("=" * 90)

    print(
        f"\nOutput directory:\n{OUTPUT_DIR}"
    )

    print("\nGenerated files:")

    print(
        "  comparison_results.csv"
    )

    print(
        "  per_class_f1_results.csv"
    )

    print(
        "  f1_comparison.png"
    )

    print(
        "  accuracy_comparison.png"
    )

    print(
        "  per_class_f1_block.png"
    )

    print(
        "  per_class_f1_document.png"
    )

    print(
        "  error_rate_comparison.png"
    )

    print(
        "  number_of_blocks.png"
    )

    print(
        "  confusion_matrix_block.png"
    )

    print(
        "  confusion_matrix_document.png"
    )