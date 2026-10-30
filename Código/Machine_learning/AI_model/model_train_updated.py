import pandas as pd
import os
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score
import joblib
import json
import time

FEATURES_DIR = "features_ai"
MODELS_DIR = "ai_model_lol"

os.makedirs(MODELS_DIR, exist_ok=True)

print(f"Models will be saved to: {MODELS_DIR}/")

train_df = pd.read_csv(
    os.path.join(FEATURES_DIR, "features_train_ai.csv")
)

val_df = pd.read_csv(
    os.path.join(FEATURES_DIR, "features_val_ai.csv")
)

test_df = pd.read_csv(
    os.path.join(FEATURES_DIR, "features_test_ai.csv")
)

feature_columns = [
    c for c in train_df.columns
    if c not in ["label", "doc_id"]
]

X_train = train_df[feature_columns]
y_train = train_df["label"]

X_val = val_df[feature_columns]
y_val = val_df["label"]

X_test = test_df[feature_columns]
y_test = test_df["label"]

with open(
    os.path.join(MODELS_DIR, "feature_order.json"),
    "w"
) as f:
    json.dump(feature_columns, f, indent=4)


print(f"Train samples : {len(X_train)}")
print(f"Val samples   : {len(X_val)}")
print(f"Test samples  : {len(X_test)}")

print("\nTrain distribution:")
print(y_train.value_counts())

print("\nValidation distribution:")
print(y_val.value_counts())

print("\nTest distribution:")
print(y_test.value_counts())


le = LabelEncoder()

y_train_encoded = le.fit_transform(y_train)
y_val_encoded = le.transform(y_val)
y_test_encoded = le.transform(y_test)

joblib.dump(
    le,
    os.path.join(MODELS_DIR, "label_encoder.joblib")
)

label_map = {
    int(encoded): str(original)
    for encoded, original in zip(
        le.transform(le.classes_),
        le.classes_
    )
}

with open(
    os.path.join(MODELS_DIR, "label_map.json"),
    "w"
) as f:
    json.dump(label_map, f, indent=4)

print("\nLabel encoding:")
print(label_map)

""" classifiers = {
    "GNB": GaussianNB(),
    "SVM": LinearSVC(C=1.0, max_iter=2000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "XGB": XGBClassifier(n_estimators=200, eval_metric="mlogloss", random_state=42),
    "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42),
} """

classifiers = {
    #"GNB": GaussianNB(),
    #"SVM": LinearSVC(C=1.0, max_iter=2000),
    #"KNN": KNeighborsClassifier(n_neighbors=5),
    #"XGB": XGBClassifier(
    #    n_estimators=200,
    #    eval_metric="mlogloss",
    #    random_state=42
    #),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        alpha=0.0001,
        batch_size=256,
        learning_rate="constant",
        learning_rate_init=0.001,
        max_iter=300,
        random_state=42
    ),
}

results = {}

best_f1 = 0
best_name = None
best_pipeline = None


for name, clf in classifiers.items():

    print(f"\n── {name} ──────────────────────────")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])

    cv_start_time = time.perf_counter()

    cv = cross_val_score(
        pipeline,
        X_train,
        y_train_encoded,
        cv=5,
        scoring="f1_macro",
        n_jobs=-1
    )

    cv_end_time = time.perf_counter() - cv_start_time

    print(
        f"CV F1 macro (train): "
        f"{cv.mean():.4f} +/- {cv.std():.4f}"
    )

    train_start = time.perf_counter()

    pipeline.fit(
        X_train,
        y_train_encoded
    )

    train_time = time.perf_counter() - train_start

    y_val_pred = pipeline.predict(X_val)

    val_f1 = f1_score(
        y_val_encoded,
        y_val_pred,
        average="macro"
    )

    val_acc = accuracy_score(
        y_val_encoded,
        y_val_pred
    )

    print(
        f"Validation — "
        f"F1 macro: {val_f1:.4f}  "
        f"Accuracy: {val_acc:.4f}"
    )

    print(
        classification_report(
            y_val_encoded,
            y_val_pred,
            target_names=le.classes_
        )
    )

    y_test_pred = pipeline.predict(X_test)

    test_f1 = f1_score(
        y_test_encoded,
        y_test_pred,
        average="macro"
    )

    test_acc = accuracy_score(
        y_test_encoded,
        y_test_pred
    )

    print(
        f"Test — "
        f"F1 macro: {test_f1:.4f}  "
        f"Accuracy: {test_acc:.4f}"
    )

    print(
        classification_report(
            y_test_encoded,
            y_test_pred,
            target_names=le.classes_
        )
    )

    results[name] = {
        "cv_f1_mean": cv.mean(),
        "cv_f1_std": cv.std(),
        "cv_time_sec": cv_end_time,
        "val_f1": val_f1,
        "val_acc": val_acc,
        "test_f1": test_f1,
        "test_acc": test_acc,
        "train_time_sec": train_time
    }

    model_path = os.path.join(
        MODELS_DIR,
        f"model_{name}.joblib"
    )

    joblib.dump(
        pipeline,
        model_path
    )

    print(f"Saved: {model_path}")

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_name = name
        best_pipeline = pipeline


print(
    "\n══ SUMMARY ══════════════════════════════════════════"
)

print(
    f"{'Model':<8} "
    f"{'CV F1':>8} "
    f"{'Val F1':>8} "
    f"{'Val Acc':>8} "
    f"{'Test F1':>8} "
    f"{'Test Acc':>9}"
    f"{'CV Time (min)':>15} "
    f"{'Train Time (min)':>18}"
)

print("-" * 55)

for name, res in sorted(
    results.items(),
    key=lambda x: x[1]["val_f1"],
    reverse=True
):
    print(
        f"{name:<8} "
        f"{res['cv_f1_mean']:>8.4f} "
        f"{res['val_f1']:>8.4f} "
        f"{res['val_acc']:>8.4f} "
        f"{res['test_f1']:>8.4f} "
        f"{res['test_acc']:>9.4f}"
        f"{res['cv_time_sec']/60:>15.2f} "
        f"{res['train_time_sec']/60:>18.2f}"
    )


print(
    f"\nBest model (by val F1): "
    f"{best_name} ({best_f1:.4f})"
)

best_path = os.path.join(
    MODELS_DIR,
    "best_model.joblib"
)

joblib.dump(
    best_pipeline,
    best_path
)

print(f"Best model saved: {best_path}")