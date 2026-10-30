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

SEEDS = [42, 123, 2024, 7, 99]
FEATURES_DIR = "features_ai"
MODELS_DIR = "multiclass"

os.makedirs(MODELS_DIR, exist_ok=True)
print(f"Everything will be saved to: {MODELS_DIR}/")

train_df = pd.read_csv(os.path.join(FEATURES_DIR, "features_train_ai.csv"))
val_df = pd.read_csv(os.path.join(FEATURES_DIR, "features_val_ai.csv"))
test_df = pd.read_csv(os.path.join(FEATURES_DIR, "features_test_ai.csv"))

feature_columns = [c for c in train_df.columns if c not in ["label", "doc_id"]]

X_train = train_df[feature_columns]
y_train = train_df["label"]
X_val = val_df[feature_columns]
y_val = val_df["label"]
X_test = test_df[feature_columns]
y_test = test_df["label"]

with open(os.path.join(MODELS_DIR, "feature_order.json"), "w") as f:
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

joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.joblib"))

label_map = {
    int(encoded): str(original)
    for encoded, original in zip(le.transform(le.classes_), le.classes_)
}
with open(os.path.join(MODELS_DIR, "label_map.json"), "w") as f:
    json.dump(label_map, f, indent=4)

print("\nLabel encoding:")
print(label_map)


def make_classifiers(seed):
    return {
        "GNB": GaussianNB(),
        "SVM": LinearSVC(C=1.0, max_iter=2000, random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "XGB": XGBClassifier(n_estimators=200, eval_metric="mlogloss", random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=seed),
    }


def run_experiment(seed):
    print("\n" + "=" * 70)
    print(f"  SEED = {seed}")
    print("=" * 70)

    seed_dir = os.path.join(MODELS_DIR, f"seed_{seed}")
    os.makedirs(seed_dir, exist_ok=True)

    classifiers = make_classifiers(seed)
    results = {}
    best_f1 = 0
    best_name = None
    best_pipeline = None

    for name, clf in classifiers.items():
        print(f"\n── {name} (seed {seed}) ──────────────────────────")

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
        cv = cross_val_score(
            pipeline,
            X_train,
            y_train_encoded,
            cv=5,
            scoring="f1_macro",
            n_jobs=-1,
        )
        print(f"CV F1 macro (train): {cv.mean():.4f} +/- {cv.std():.4f}")

        pipeline.fit(X_train, y_train_encoded)

        y_val_pred = pipeline.predict(X_val)
        val_f1 = f1_score(y_val_encoded, y_val_pred, average="macro")
        val_acc = accuracy_score(y_val_encoded, y_val_pred)
        print(f"Validation — F1 macro: {val_f1:.4f}  Accuracy: {val_acc:.4f}")
        print(classification_report(y_val_encoded, y_val_pred, target_names=le.classes_))

        y_test_pred = pipeline.predict(X_test)
        test_f1 = f1_score(y_test_encoded, y_test_pred, average="macro")
        test_acc = accuracy_score(y_test_encoded, y_test_pred)
        print(f"Test — F1 macro: {test_f1:.4f}  Accuracy: {test_acc:.4f}")
        print(classification_report(y_test_encoded, y_test_pred, target_names=le.classes_))

        reports = {
            "val": classification_report(
                y_val_encoded, y_val_pred, target_names=le.classes_, output_dict=True
            ),
            "test": classification_report(
                y_test_encoded, y_test_pred, target_names=le.classes_, output_dict=True
            ),
        }
        with open(os.path.join(seed_dir, f"report_{name}.json"), "w") as f:
            json.dump(reports, f, indent=4)

        results[name] = {
            "cv_f1": cv.mean(),
            "val_f1": val_f1,
            "val_acc": val_acc,
            "test_f1": test_f1,
            "test_acc": test_acc,
        }

        model_path = os.path.join(seed_dir, f"model_{name}.joblib")
        joblib.dump(pipeline, model_path)
        print(f"Saved: {model_path}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_name = name
            best_pipeline = pipeline

    print(f"\nBest model for seed {seed} (by val F1): {best_name} ({best_f1:.4f})")
    joblib.dump(best_pipeline, os.path.join(seed_dir, "best_model.joblib"))
    with open(os.path.join(seed_dir, "best_model.json"), "w") as f:
        json.dump({"name": best_name, "val_f1": best_f1}, f, indent=4)

    return results

rows = []
for seed in SEEDS:
    res = run_experiment(seed)
    for model_name, metrics in res.items():
        rows.append({"seed": seed, "model": model_name, **metrics})

all_results = pd.DataFrame(rows)
all_results.to_csv(os.path.join(MODELS_DIR, "results_per_seed.csv"), index=False)

metrics = ["cv_f1", "val_f1", "val_acc", "test_f1", "test_acc"]
summary = all_results.groupby("model")[metrics].agg(["mean", "std"])
summary.to_csv(os.path.join(MODELS_DIR, "results_summary.csv"))

print("\n" + "=" * 90)
print(f"  SUMMARY OVER {len(SEEDS)} SEEDS {SEEDS}  (mean ± std)")
print("=" * 90)
header = f"{'Model':<8}" + "".join(f"{m:>18}" for m in metrics)
print(header)
print("-" * len(header))
order = summary[("val_f1", "mean")].sort_values(ascending=False).index
for model_name in order:
    line = f"{model_name:<8}"
    for m in metrics:
        mean = summary.loc[model_name, (m, "mean")]
        std = summary.loc[model_name, (m, "std")]
        line += f"{mean:>10.4f}±{std:<7.4f}"
    print(line)

print(f"\nPer-seed results saved to: {MODELS_DIR}/results_per_seed.csv")
print(f"Summary saved to:          {MODELS_DIR}/results_summary.csv")