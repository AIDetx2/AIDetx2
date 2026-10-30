from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

ML_CSV = Path("hybrid_evaluation_ml/hybrid_block_results.csv")
DL_CSV = Path("hybrid_evaluation_dl/hybrid_block_results.csv")

OUTPUT_DIR = Path("hybrid_evaluation/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "hybrid_localization_examples.png"


DOCUMENTS = [
    {
        "file": "human_hybrid1.txt.txt",
        "origin": "human",
        "title": "(a) Human text with AI-generated content",
    },
    {
        "file": "ai_hybrid1_claude.txt.txt",
        "origin": "ai",
        "title": "(b) AI text with human-written content",
    },
]

def load_results(path):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")

    required_columns = {
        "file",
        "block",
        "start",
        "end",
        "true_label",
        "predicted_label",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{path} is missing columns: {sorted(missing)}"
        )

    return df


def convert_true_label(label, document_origin):
    if label == "Human":
        return 0

    if label == "AI":
        return 1

    if label == "Mixed":
        if document_origin == "human":
            return 1

        if document_origin == "ai":
            return 0

    raise ValueError(
        f"Unexpected true label '{label}' "
        f"for document origin '{document_origin}'."
    )


def convert_prediction_label(label):
    if label == "Human":
        return 0

    if label == "AI":
        return 1

    raise ValueError(
        f"Unexpected prediction label: {label}"
    )


def get_document(df, filename):
    document = df[df["file"] == filename].copy()

    if document.empty:
        raise ValueError(
            f"Document '{filename}' was not found in the CSV."
        )

    print(f"Document '{filename}' has {len(document)} blocks.")

    return document.sort_values("block").reset_index(drop=True)

ml = load_results(ML_CSV)
dl = load_results(DL_CSV)

for document_info in DOCUMENTS:

    filename = document_info["file"]

    get_document(ml, filename)
    get_document(dl, filename)

fig, axes = plt.subplots(
    nrows=2,
    ncols=1,
    figsize=(16, 6),
    constrained_layout=True,
)

colors = {
    0: "#2E8B57",
    1: "#E53935",
}

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
})

row_labels = [
    "Ground truth",
    "ML",
    "DL",
]

for ax, document_info in zip(axes, DOCUMENTS):

    filename = document_info["file"]
    origin = document_info["origin"]
    title = document_info["title"]

    ml_doc = get_document(ml, filename)
    dl_doc = get_document(dl, filename)

    if list(ml_doc["block"]) != list(dl_doc["block"]):
        raise ValueError(
            f"ML and DL block structures differ for {filename}."
        )

    blocks = ml_doc["block"].tolist()

    ground_truth = [
        convert_true_label(label, origin)
        for label in ml_doc["true_label"]
    ]

    ml_predictions = [
        convert_prediction_label(label)
        for label in ml_doc["predicted_label"]
    ]

    dl_predictions = [
        convert_prediction_label(label)
        for label in dl_doc["predicted_label"]
    ]

    data = [
        ground_truth,
        ml_predictions,
        dl_predictions,
    ]

    n_blocks = len(blocks)

    for row in range(3):

        for col in range(n_blocks):

            value = data[row][col]

            rectangle = Rectangle(
                (col, row),
                1,
                1,
                facecolor=colors[value],
                edgecolor="white",
                linewidth=0.8,
            )

            ax.add_patch(rectangle)

    ax.set_xlim(0, n_blocks)
    ax.set_ylim(3, 0)

    ax.set_yticks(
        [0.5, 1.5, 2.5]
    )

    ax.set_yticklabels(row_labels,fontsize=14)

    ax.set_xticks(
        [i + 0.5 for i in range(n_blocks)]
    )

    ax.set_xticklabels(blocks,fontsize=12)

    ax.set_xlabel(
        "Sliding-window block",
        fontsize=14,
        labelpad=8,
    )

    ax.set_xticks(
        range(n_blocks + 1),
        minor=True,
    )

    ax.set_yticks(
        range(4),
        minor=True,
    )

    ax.grid(
        which="minor",
        color="#FFFFFF",
        linewidth=1.0,

    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False,
    )

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=12,
        length=0,
        pad=5,
    )

    ax.set_title(
        title,
        loc="left",
        fontsize=16,
        fontweight="bold",
        pad=10
    )

legend_elements = [
    Patch(
        facecolor=colors[0],
        label="Human",
    ),
    Patch(
        facecolor=colors[1],
        label="AI",
    ),
]

fig.legend(
    handles=legend_elements,
    loc="upper center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.5, 1.02),
)

fig.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.15
)

plt.close(fig)

print(f"Saved figure to: {OUTPUT_FILE}")