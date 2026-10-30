import csv
import os
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

FEATURES_DIR = "../../AI_model/features_ai"
MODELS_DIR = "../../AI_model/ai_model_hyperparam_tuning_final"

LABEL_COL = "label"
GROUP_COL = "doc_id"

EVALUATION_SPLIT = "test"

RANK_BY = "Macro F1"

SAVE_CSV = "metrics_comparison_ai_final.csv"

MODEL_NAMES = [
    "GNB",
    "SVM",
    "KNN",
    "XGB",
    "MLP",
]

def load_models(model_paths):

    models = {}

    for name, path in model_paths.items():

        if not os.path.exists(path):
            print(f"WARNING: Model not found: {path}")
            continue

        print(f"Loading {name}: {path}")

        models[name] = joblib.load(path)

    return models

def load_evaluation_set():

    split_files = {
        "val": "features_val_ai.csv",
        "test": "features_test_ai.csv",
    }

    if EVALUATION_SPLIT not in split_files:
        raise ValueError(
            f"Invalid EVALUATION_SPLIT: {EVALUATION_SPLIT}. "
            f"Use 'val' or 'test'."
        )

    csv_path = os.path.join(
        FEATURES_DIR,
        split_files[EVALUATION_SPLIT],
    )

    print(f"\nLoading evaluation set: {csv_path}")

    df = pd.read_csv(csv_path)

    feature_columns = [
        c for c in df.columns
        if c not in [LABEL_COL, GROUP_COL]
    ]

    X = df[feature_columns]
    y = df[LABEL_COL]

    print(f"Samples: {len(X)}")
    print("\nClass distribution:")
    print(y.value_counts())

    return X, y

def evaluate_all(models, X, y):

    results = {}

    for name, model in models.items():

        print(f"\nEvaluating {name}...")

        y_pred = model.predict(X)

        accuracy = accuracy_score(
            y,
            y_pred,
        )

        precision_macro = precision_score(
            y,
            y_pred,
            average="macro",
            zero_division=0,
        )

        recall_macro = recall_score(
            y,
            y_pred,
            average="macro",
            zero_division=0,
        )

        f1_macro = f1_score(
            y,
            y_pred,
            average="macro",
            zero_division=0,
        )

        f1_weighted = f1_score(
            y,
            y_pred,
            average="weighted",
            zero_division=0,
        )

        results[name] = {
            "Accuracy": accuracy,
            "Macro Precision": precision_macro,
            "Macro Recall": recall_macro,
            "Macro F1": f1_macro,
            "Weighted F1": f1_weighted,
        }

    return results

def print_table(results, rank_by):

    if not results:
        print("\nNo models were evaluated.")
        return

    sorted_results = sorted(
        results.items(),
        key=lambda x: x[1][rank_by],
        reverse=True,
    )

    print(
        "\n"
        "════════════════════════════════════════════════════════════"
    )

    print(
        f"{'Model':<8} "
        f"{'Accuracy':>10} "
        f"{'Precision':>11} "
        f"{'Recall':>10} "
        f"{'Macro F1':>10} "
        f"{'Weighted F1':>12}"
    )

    print(
        "────────────────────────────────────────────────────────────"
    )

    for name, metrics in sorted_results:

        print(
            f"{name:<8} "
            f"{metrics['Accuracy']:>10.4f} "
            f"{metrics['Macro Precision']:>11.4f} "
            f"{metrics['Macro Recall']:>10.4f} "
            f"{metrics['Macro F1']:>10.4f} "
            f"{metrics['Weighted F1']:>12.4f}"
        )

    print(
        "════════════════════════════════════════════════════════════"
    )

    best_name = sorted_results[0][0]
    best_score = sorted_results[0][1][rank_by]

    print(
        f"\nBest model by {rank_by}: "
        f"{best_name} ({best_score:.4f})"
    )

if __name__ == "__main__":
    model_paths = {
        name: os.path.join(
            MODELS_DIR,
            f"model_{name}.joblib",
        )
        for name in MODEL_NAMES
    }

    models = load_models(model_paths)

    X_eval, y_eval = load_evaluation_set()

    label_encoder_path = os.path.join(
        MODELS_DIR,
        "label_encoder.joblib",
    )

    label_encoder = joblib.load(
        label_encoder_path
    )

    y_eval_encoded = label_encoder.transform(
        y_eval
    )

    results = evaluate_all(
        models,
        X_eval,
        y_eval_encoded,
    )

    print_table(
        results,
        rank_by=RANK_BY,
    )

    if SAVE_CSV:

        with open(
            SAVE_CSV,
            "w",
            newline="",
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "Model",
                "Accuracy",
                "Macro Precision",
                "Macro Recall",
                "Macro F1",
                "Weighted F1",
            ])

            for name, metrics in results.items():

                writer.writerow([
                    name,
                    metrics["Accuracy"],
                    metrics["Macro Precision"],
                    metrics["Macro Recall"],
                    metrics["Macro F1"],
                    metrics["Weighted F1"],
                ])

        print(
            f"\nSaved metrics table to: {SAVE_CSV}"
        )