from pathlib import Path
import re

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

RESULTS_DIR = Path("batch_results_ml")
OUTPUT_DIR = Path("hybrid_evaluation_ml")

GROUND_TRUTH = {

    "ai_hybrid1_claude.txt.txt": {
        "human": [(1, 15)],
        "ai": [],
        "mixed": [],
    },

    "ai_hybrid2_claude.txt.txt": {
        "human": [(1, 15)],
        "ai": [],
        "mixed": [],
    },

    "ai_hybrid3_deepseek.txt.txt": {
        "human": [(1, 4)],
        "ai": [],
        "mixed": [],
    },

    "ai_hybrid4_deepseek.txt.txt": {
        "human": [(1, 4),(6,10),(12,13)],
        "ai": [],
        "mixed": [(5,5),(11,11)],
    },

    "ai_hybrid5_gemini.txt.txt": {
        "human": [(1, 6)],
        "ai": [],
        "mixed": [],
    },

    "ai_hybrid6_gemini.txt.txt": {
        "human": [(2, 3),(5,15)],
        "ai": [],
        "mixed": [(1,1),(4,4),(16,16)],
    },

    "ai_hybrid7_chat.txt.txt": {
        "human": [(1,1)],
        "ai": [],
        "mixed": [],
    },

    "ai_hybrid8_chat.txt.txt": {
        "human": [(4, 12)],
        "ai": [(1,3),(14,14)],
        "mixed": [(13,13)],
    },

    "ai_hybrid9_grok.txt.txt": {
        "human": [(1,1),(4,7),(9,16)],
        "ai": [],
        "mixed": [(2,3),(8,8)],
    },

    "ai_hybrid10_grok.txt.txt": {
        "human": [(1,7)],
        "ai": [],
        "mixed": [],
    },

    "human_hybrid1.txt.txt": {
        "human": [(1, 18)],
        "ai": [],
        "mixed": [],
    },

    "human_hybrid2.txt.txt": {
        "human": [(1, 12)],
        "ai": [],
        "mixed": [],
    },

    "human_hybrid3.txt.txt": {
        "human": [(1, 6),(9, 18)],
        "ai": [],
        "mixed": [(7, 8)],
    },

    "human_hybrid4.txt.txt": {
        "human": [(3, 16),(19,19)],
        "ai": [(1, 2)],
        "mixed": [(17,18)],
    },

    "human_hybrid5.txt.txt": {
        "human": [(1, 11 )],
        "ai": [],
        "mixed": [],
    },
    "human_hybrid6.txt.txt": {
        "human": [(1, 3),(6,14)],
        "ai": [],
        "mixed": [(4, 5)],
    },
    "human_hybrid7.txt.txt": {
        "human": [(1, 10)],
        "ai": [],
        "mixed": [],
    },
    "human_hybrid8.txt.txt": {
        "human": [(1, 12)],
        "ai": [],
        "mixed": [],
    },
    "human_hybrid9.txt.txt": {
        "human": [(1, 16)],
        "ai": [],
        "mixed": [],
    },
    "human_hybrid10.txt.txt": {
        "human": [(1, 18)],
        "ai": [],
        "mixed": [],
    },
}

def expand_ranges(ranges):
    blocks = set()

    for start, end in ranges:

        if start > end:
            raise ValueError(
                f"Invalid block range: ({start}, {end})"
            )

        blocks.update(
            range(start, end + 1)
        )

    return blocks


def parse_prediction_file(path):
    results = []

    pattern = re.compile(
        r"│\s*(\d+)\s*│\s*"
        r"(\d+)\s*│\s*"
        r"(\d+)\s*│\s*"
        r"(Human|AI)\s*│"
    )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        content = file.read()

    for match in pattern.finditer(content):

        block = int(match.group(1))
        start = int(match.group(2))
        end = int(match.group(3))
        predicted_label = match.group(4)

        results.append(
            {
                "block": block,
                "start": start,
                "end": end,
                "predicted_label": predicted_label,
            }
        )

    return results

def validate_ground_truth(
    filename,
    total_blocks,
):

    if filename not in GROUND_TRUTH:

        raise ValueError(
            f"\nNo ground-truth annotation found for:\n"
            f"    {filename}\n\n"
            f"Add it to GROUND_TRUTH."
        )

    annotation = GROUND_TRUTH[filename]

    required_categories = {
        "human",
        "ai",
        "mixed",
    }

    missing_categories = (
        required_categories
        - set(annotation.keys())
    )

    if missing_categories:

        raise ValueError(
            f"\n{filename} is missing categories: "
            f"{sorted(missing_categories)}"
        )

    human_blocks = expand_ranges(
        annotation["human"]
    )

    ai_blocks = expand_ranges(
        annotation["ai"]
    )

    mixed_blocks = expand_ranges(
        annotation["mixed"]
    )

    human_ai = human_blocks & ai_blocks
    human_mixed = human_blocks & mixed_blocks
    ai_mixed = ai_blocks & mixed_blocks

    overlaps = (
        human_ai
        | human_mixed
        | ai_mixed
    )

    if overlaps:

        raise ValueError(
            f"\n{filename}\n"
            f"Ground-truth overlap detected.\n"
            f"Blocks assigned to multiple categories:\n"
            f"    {sorted(overlaps)}"
        )

    all_annotated = (
        human_blocks
        | ai_blocks
        | mixed_blocks
    )

    invalid = {
        block
        for block in all_annotated
        if block < 1 or block > total_blocks
    }

    if invalid:

        raise ValueError(
            f"\n{filename}\n"
            f"Ground-truth contains blocks that do not exist.\n"
            f"Total blocks: {total_blocks}\n"
            f"Invalid blocks: {sorted(invalid)}"
        )

    expected_blocks = set(
        range(1, total_blocks + 1)
    )

    missing = (
        expected_blocks
        - all_annotated
    )

    if missing:

        raise ValueError(
            f"\n{filename}\n"
            f"Not all blocks have ground-truth labels.\n"
            f"Unannotated blocks:\n"
            f"    {sorted(missing)}"
        )

    return (
        human_blocks,
        ai_blocks,
        mixed_blocks,
    )

def assign_ground_truth(
    blocks,
    human_blocks,
    ai_blocks,
    mixed_blocks,
):

    rows = []

    for block_data in blocks:

        block = block_data["block"]

        if block in human_blocks:
            true_label = "Human"

        elif block in ai_blocks:
            true_label = "AI"

        elif block in mixed_blocks:
            true_label = "Mixed"

        else:
            raise RuntimeError(
                f"Block {block} has no ground-truth label."
            )

        rows.append(
            {
                "block": block,
                "start": block_data["start"],
                "end": block_data["end"],
                "true_label": true_label,
                "predicted_label": (
                    block_data["predicted_label"]
                ),
            }
        )

    return rows

def calculate_binary_metrics(df):
    evaluation_df = df[
        df["true_label"].isin(
            ["Human", "AI"]
        )
    ].copy()

    if evaluation_df.empty:

        return {
            "samples": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "human_f1": None,
            "ai_f1": None,
        }

    y_true = evaluation_df[
        "true_label"
    ]

    y_pred = evaluation_df[
        "predicted_label"
    ]

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        labels=["Human", "AI"],
        average="macro",
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        labels=["Human", "AI"],
        average="macro",
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        labels=["Human", "AI"],
        average="macro",
        zero_division=0,
    )

    class_f1 = f1_score(
        y_true,
        y_pred,
        labels=["Human", "AI"],
        average=None,
        zero_division=0,
    )

    return {
        "samples": len(evaluation_df),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "human_f1": class_f1[0],
        "ai_f1": class_f1[1],
    }

def calculate_mixed_metrics(df):
    mixed_df = df[
        df["true_label"] == "Mixed"
    ]

    total = len(mixed_df)

    if total == 0:

        return {
            "mixed_blocks": 0,
            "predicted_ai": 0,
            "predicted_human": 0,
            "ai_rate": None,
        }

    predicted_ai = (
        mixed_df["predicted_label"] == "AI"
    ).sum()

    predicted_human = (
        mixed_df["predicted_label"] == "Human"
    ).sum()

    return {
        "mixed_blocks": total,
        "predicted_ai": predicted_ai,
        "predicted_human": predicted_human,
        "ai_rate": predicted_ai / total,
    }

def create_confusion_matrix(df):
    evaluation_df = df[
        df["true_label"].isin(
            ["Human", "AI"]
        )
    ]

    matrix = confusion_matrix(
        evaluation_df["true_label"],
        evaluation_df["predicted_label"],
        labels=["Human", "AI"],
    )

    return pd.DataFrame(
        matrix,
        index=[
            "True Human",
            "True AI",
        ],
        columns=[
            "Pred Human",
            "Pred AI",
        ],
    )

def process_file(path):
    print()
    print("=" * 70)
    print(path.name)
    print("=" * 70)

    blocks = parse_prediction_file(path)

    if not blocks:

        raise ValueError(
            f"No prediction blocks found in {path}"
        )

    blocks.sort(
        key=lambda item: item["block"]
    )

    total_blocks = len(blocks)

    print(
        f"Detected blocks: {total_blocks}"
    )
    (
        human_blocks,
        ai_blocks,
        mixed_blocks,
    ) = validate_ground_truth(
        path.name,
        total_blocks,
    )

    print(
        f"Human blocks:     {len(human_blocks)}"
    )

    print(
        f"AI blocks:        {len(ai_blocks)}"
    )

    print(
        f"Mixed blocks:     {len(mixed_blocks)}"
    )

    rows = assign_ground_truth(
        blocks,
        human_blocks,
        ai_blocks,
        mixed_blocks,
    )

    df = pd.DataFrame(rows)

    metrics = calculate_binary_metrics(df)

    mixed_metrics = calculate_mixed_metrics(df)

    print()
    print(
        "-" * 70
    )
    print("BLOCK PREDICTIONS")
    print(
        "-" * 70
    )

    for _, row in df.iterrows():

        correct = ""

        if row["true_label"] != "Mixed":

            if (
                row["true_label"]
                == row["predicted_label"]
            ):
                correct = "✓"
            else:
                correct = "✗"

        print(
            f"Block {int(row['block']):3d}: "
            f"{row['true_label']:<6} -> "
            f"{row['predicted_label']:<6} "
            f"{correct}"
        )

    print()
    print(
        "-" * 70
    )
    print("BINARY METRICS")
    print(
        "-" * 70
    )

    print(
        f"Evaluated blocks: "
        f"{metrics['samples']}"
    )

    print(
        f"Accuracy:         "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Macro Precision:   "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Macro Recall:      "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"Macro F1:          "
        f"{metrics['f1']:.4f}"
    )

    print(
        f"Human F1:          "
        f"{metrics['human_f1']:.4f}"
    )

    print(
        f"AI F1:             "
        f"{metrics['ai_f1']:.4f}"
    )

    print()
    print(
        "-" * 70
    )
    print("MIXED BLOCKS")
    print(
        "-" * 70
    )

    print(
        f"Mixed blocks:      "
        f"{mixed_metrics['mixed_blocks']}"
    )

    if mixed_metrics["mixed_blocks"]:

        print(
            f"Predicted AI:      "
            f"{mixed_metrics['predicted_ai']}"
        )

        print(
            f"Predicted Human:   "
            f"{mixed_metrics['predicted_human']}"
        )

        print(
            f"AI prediction rate:"
            f" {mixed_metrics['ai_rate']:.2%}"
        )

    return {
        "df": df,
        "metrics": metrics,
        "mixed_metrics": mixed_metrics,
    }

def main():

    if not RESULTS_DIR.exists():

        raise FileNotFoundError(
            f"Results directory does not exist:\n"
            f"    {RESULTS_DIR.resolve()}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = sorted(
        RESULTS_DIR.glob("*.txt")
    )

    if not files:

        raise FileNotFoundError(
            f"No .txt result files found in:\n"
            f"    {RESULTS_DIR.resolve()}"
        )

    print("=" * 70)
    print("AIDetx2 HYBRID TEXT EVALUATION")
    print("=" * 70)

    print(
        f"Result files: {len(files)}"
    )

    print(
        f"Ground-truth annotations: "
        f"{len(GROUND_TRUTH)}"
    )

    missing_annotations = [
        path.name
        for path in files
        if path.name not in GROUND_TRUTH
    ]

    if missing_annotations:

        raise ValueError(
            "\nThe following result files do not have "
            "ground-truth annotations:\n\n"
            + "\n".join(
                f"    {name}"
                for name in missing_annotations
            )
        )
    all_blocks = []
    document_results = []

    for path in files:

        result = process_file(path)

        df = result["df"]

        metrics = result["metrics"]

        mixed_metrics = result[
            "mixed_metrics"
        ]

        df.insert(
            0,
            "file",
            path.name,
        )

        all_blocks.append(df)

        document_results.append(
            {
                "file": path.name,

                "total_blocks": len(df),

                "human_blocks": (
                    df["true_label"]
                    == "Human"
                ).sum(),

                "ai_blocks": (
                    df["true_label"]
                    == "AI"
                ).sum(),

                "mixed_blocks": (
                    df["true_label"]
                    == "Mixed"
                ).sum(),

                "evaluated_blocks":
                    metrics["samples"],

                "accuracy":
                    metrics["accuracy"],

                "precision_macro":
                    metrics["precision"],

                "recall_macro":
                    metrics["recall"],

                "f1_macro":
                    metrics["f1"],

                "human_f1":
                    metrics["human_f1"],

                "ai_f1":
                    metrics["ai_f1"],

                "mixed_predicted_ai":
                    mixed_metrics[
                        "predicted_ai"
                    ],

                "mixed_predicted_human":
                    mixed_metrics[
                        "predicted_human"
                    ],

                "mixed_ai_rate":
                    mixed_metrics[
                        "ai_rate"
                    ],
            }
        )

    blocks_df = pd.concat(
        all_blocks,
        ignore_index=True,
    )

    documents_df = pd.DataFrame(
        document_results
    )

    overall_metrics = (
        calculate_binary_metrics(
            blocks_df
        )
    )

    overall_mixed = (
        calculate_mixed_metrics(
            blocks_df
        )
    )

    blocks_df.to_csv(
        OUTPUT_DIR
        / "hybrid_block_results.csv",
        index=False,
    )

    documents_df.to_csv(
        OUTPUT_DIR
        / "hybrid_document_results.csv",
        index=False,
    )

    confusion_df = create_confusion_matrix(
        blocks_df
    )

    confusion_df.to_csv(
        OUTPUT_DIR
        / "hybrid_confusion_matrix.csv"
    )

    overall_results = pd.DataFrame(
        [
            {
                "documents":
                    len(documents_df),

                "total_blocks":
                    len(blocks_df),

                "evaluated_blocks":
                    overall_metrics[
                        "samples"
                    ],

                "human_blocks":
                    (
                        blocks_df[
                            "true_label"
                        ] == "Human"
                    ).sum(),

                "ai_blocks":
                    (
                        blocks_df[
                            "true_label"
                        ] == "AI"
                    ).sum(),

                "mixed_blocks":
                    (
                        blocks_df[
                            "true_label"
                        ] == "Mixed"
                    ).sum(),

                "accuracy":
                    overall_metrics[
                        "accuracy"
                    ],

                "precision_macro":
                    overall_metrics[
                        "precision"
                    ],

                "recall_macro":
                    overall_metrics[
                        "recall"
                    ],

                "f1_macro":
                    overall_metrics[
                        "f1"
                    ],

                "human_f1":
                    overall_metrics[
                        "human_f1"
                    ],

                "ai_f1":
                    overall_metrics[
                        "ai_f1"
                    ],

                "mixed_predicted_ai":
                    overall_mixed[
                        "predicted_ai"
                    ],

                "mixed_predicted_human":
                    overall_mixed[
                        "predicted_human"
                    ],

                "mixed_ai_rate":
                    overall_mixed[
                        "ai_rate"
                    ],
            }
        ]
    )

    overall_results.to_csv(
        OUTPUT_DIR
        / "hybrid_overall_metrics.csv",
        index=False,
    )

    print()
    print()
    print("=" * 70)
    print("OVERALL RESULTS")
    print("=" * 70)

    print(
        f"Documents:        "
        f"{len(documents_df)}"
    )

    print(
        f"Total blocks:     "
        f"{len(blocks_df)}"
    )

    print(
        f"Human blocks:     "
        f"{(
            blocks_df['true_label']
            == 'Human'
        ).sum()}"
    )

    print(
        f"AI blocks:        "
        f"{(
            blocks_df['true_label']
            == 'AI'
        ).sum()}"
    )

    print(
        f"Mixed blocks:     "
        f"{(
            blocks_df['true_label']
            == 'Mixed'
        ).sum()}"
    )

    print()
    print(
        "-" * 70
    )
    print("BINARY HUMAN vs AI")
    print(
        "-" * 70
    )

    print(
        f"Evaluated blocks: "
        f"{overall_metrics['samples']}"
    )

    print(
        f"Accuracy:         "
        f"{overall_metrics['accuracy']:.4f}"
    )

    print(
        f"Macro Precision:   "
        f"{overall_metrics['precision']:.4f}"
    )

    print(
        f"Macro Recall:      "
        f"{overall_metrics['recall']:.4f}"
    )

    print(
        f"Macro F1:          "
        f"{overall_metrics['f1']:.4f}"
    )

    print(
        f"Human F1:          "
        f"{overall_metrics['human_f1']:.4f}"
    )

    print(
        f"AI F1:             "
        f"{overall_metrics['ai_f1']:.4f}"
    )

    print()
    print(
        "-" * 70
    )
    print("MIXED BLOCKS")
    print(
        "-" * 70
    )

    print(
        f"Mixed blocks:      "
        f"{overall_mixed['mixed_blocks']}"
    )

    if overall_mixed["mixed_blocks"]:

        print(
            f"Predicted AI:      "
            f"{overall_mixed['predicted_ai']}"
        )

        print(
            f"Predicted Human:   "
            f"{overall_mixed['predicted_human']}"
        )

        print(
            f"AI prediction rate:"
            f" {overall_mixed['ai_rate']:.2%}"
        )

    print()
    print(
        "-" * 70
    )
    print("OUTPUT FILES")
    print(
        "-" * 70
    )

    print(
        OUTPUT_DIR
        / "hybrid_block_results.csv"
    )

    print(
        OUTPUT_DIR
        / "hybrid_document_results.csv"
    )

    print(
        OUTPUT_DIR
        / "hybrid_overall_metrics.csv"
    )

    print(
        OUTPUT_DIR
        / "hybrid_confusion_matrix.csv"
    )


if __name__ == "__main__":
    main()