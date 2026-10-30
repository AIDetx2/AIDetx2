import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

MODEL_PATH = (
    "../../AI_model/ai_model_hyperparam_tuning_final/"
    "model_MLP.joblib"
)

DATA_PATH = (
    "unseen_features_multiclass.csv"
)

LABEL_ENCODER_PATH = (
    "../../AI_model/ai_model_hyperparam_tuning_final/"
    "label_encoder.joblib"
)

OUTPUT_DIR = (
    "multiclass_results"
)

PREDICTIONS_CSV = (
    f"{OUTPUT_DIR}/unseen_predictions.csv"
)

COUNTS_CSV = (
    f"{OUTPUT_DIR}/unseen_prediction_counts.csv"
)

PERCENTAGES_CSV = (
    f"{OUTPUT_DIR}/unseen_prediction_percentages.csv"
)

PROBABILITIES_CSV = (
    f"{OUTPUT_DIR}/unseen_prediction_probabilities.csv"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

print("=" * 70)
print("UNSEEN MULTICLASS GENERALIZATION TEST")
print("=" * 70)

print(
    f"\nLoading trained model:\n{MODEL_PATH}"
)

if not os.path.exists(MODEL_PATH):
    raise SystemExit(
        f"Model not found:\n{MODEL_PATH}"
    )

model = joblib.load(
    MODEL_PATH
)

print(
    f"\nLoading label encoder:\n"
    f"{LABEL_ENCODER_PATH}"
)

if not os.path.exists(LABEL_ENCODER_PATH):
    raise SystemExit(
        f"Label encoder not found:\n"
        f"{LABEL_ENCODER_PATH}"
    )

label_encoder = joblib.load(
    LABEL_ENCODER_PATH
)

print(
    "\nTraining classes known by the model:"
)

for i, class_name in enumerate(
    label_encoder.classes_
):
    print(
        f"  {i}: {class_name}"
    )

print(
    f"\nLoading unseen feature data:\n"
    f"{DATA_PATH}"
)

if not os.path.exists(DATA_PATH):
    raise SystemExit(
        f"Feature CSV not found:\n"
        f"{DATA_PATH}"
    )

df = pd.read_csv(
    DATA_PATH
)

print(
    f"\nLoaded {len(df):,} samples."
)

required_columns = [
    "label",
    "doc_id"
]

missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise SystemExit(
        "Missing required columns:\n"
        + "\n".join(missing_columns)
    )

print(
    "\nUnseen generators:"
)

for source, count in (
    df["label"]
    .value_counts()
    .sort_index()
    .items()
):

    print(
        f"  {source:<25} {count:,}"
    )

if hasattr(model, "feature_names_in_"):

    feature_columns = list(
        model.feature_names_in_
    )

    print(
        f"\nUsing {len(feature_columns)} "
        "features from model.feature_names_in_."
    )

    missing_features = [
        col
        for col in feature_columns
        if col not in df.columns
    ]

    if missing_features:

        raise SystemExit(
            "\nThe following model features are missing "
            "from the unseen CSV:\n"
            + "\n".join(missing_features)
        )

    X = df[
        feature_columns
    ]

else:
    metadata_columns = [
        "label",
        "doc_id"
    ]

    feature_columns = [
        col
        for col in df.columns
        if col not in metadata_columns
    ]

    X = df[
        feature_columns
    ]

    print(
        f"\nUsing {len(feature_columns)} "
        "feature columns."
    )

print(
    "\nRunning predictions..."
)

predicted_encoded = model.predict(
    X
)

predicted_labels = (
    label_encoder
    .inverse_transform(
        predicted_encoded.astype(int)
    )
)

results_df = pd.DataFrame({
    "doc_id": df["doc_id"],
    "true_source": df["label"],
    "predicted_class": predicted_labels
})

if hasattr(model, "predict_proba"):

    print(
        "\nModel supports predict_proba()."
    )

    probabilities = model.predict_proba(
        X
    )

    predicted_confidence = (
        probabilities.max(axis=1)
    )

    results_df[
        "prediction_confidence"
    ] = predicted_confidence

else:

    probabilities = None

    print(
        "\nModel does not support predict_proba()."
    )

results_df.to_csv(
    PREDICTIONS_CSV,
    index=False
)

print(
    f"\nSaved document predictions:\n"
    f"{PREDICTIONS_CSV}"
)

training_classes = list(
    label_encoder.classes_
)

unseen_sources = sorted(
    df["label"].unique()
)

count_matrix = pd.DataFrame(
    0,
    index=unseen_sources,
    columns=training_classes,
    dtype=int
)


for source in unseen_sources:

    source_mask = (
        results_df["true_source"]
        == source
    )

    predictions_for_source = (
        results_df
        .loc[
            source_mask,
            "predicted_class"
        ]
        .value_counts()
    )

    for predicted_class, count in (
        predictions_for_source.items()
    ):

        if predicted_class in count_matrix.columns:

            count_matrix.loc[
                source,
                predicted_class
            ] = int(count)

count_matrix.to_csv(
    COUNTS_CSV
)

print(
    f"Saved prediction counts:\n"
    f"{COUNTS_CSV}"
)

percentage_matrix = (
    count_matrix
    .div(
        count_matrix.sum(axis=1),
        axis=0
    )
    * 100
)

percentage_matrix = (
    percentage_matrix
    .fillna(0)
    .round(2)
)

percentage_matrix.to_csv(
    PERCENTAGES_CSV
)

print(
    f"Saved prediction percentages:\n"
    f"{PERCENTAGES_CSV}"
)

if probabilities is not None:

    print(
        "\nCalculating average prediction "
        "probabilities by unseen generator..."
    )

    probability_rows = []

    for source in unseen_sources:

        mask = (
            df["label"] == source
        )

        source_probabilities = (
            probabilities[mask]
        )

        mean_probabilities = (
            source_probabilities
            .mean(axis=0)
        )

        row = {
            "true_source": source
        }

        for i, class_name in enumerate(
            training_classes
        ):

            row[
                f"prob_{class_name}"
            ] = mean_probabilities[i]

        probability_rows.append(
            row
        )

    probability_df = pd.DataFrame(
        probability_rows
    )

    probability_df.to_csv(
        PROBABILITIES_CSV,
        index=False
    )

    print(
        f"Saved average probabilities:\n"
        f"{PROBABILITIES_CSV}"
    )

print("\n" + "=" * 70)
print("PREDICTION DISTRIBUTION")
print("=" * 70)

print(
    "\nCounts:"
)

print(
    count_matrix.to_string()
)

print(
    "\nPercentages:"
)

print(
    percentage_matrix.to_string()
)

print("\n" + "=" * 70)
print("MOST COMMON PREDICTION PER UNSEEN GENERATOR")
print("=" * 70)

for source in unseen_sources:

    row = percentage_matrix.loc[
        source
    ]

    predicted_class = row.idxmax()
    percentage = row.max()

    print(
        f"{source:<25} -> "
        f"{predicted_class:<20} "
        f"({percentage:.2f}%)"
    )

print("\n" + "=" * 70)
print("OVERALL PREDICTION DISTRIBUTION")
print("=" * 70)

overall_distribution = (
    results_df["predicted_class"]
    .value_counts()
    .reindex(
        training_classes,
        fill_value=0
    )
)

overall_percentage = (
    overall_distribution
    / len(results_df)
    * 100
)

for class_name in training_classes:

    print(
        f"{class_name:<20} "
        f"{overall_distribution[class_name]:>8,} "
        f"({overall_percentage[class_name]:6.2f}%)"
    )

print("\n" + "=" * 70)
print("DONE")