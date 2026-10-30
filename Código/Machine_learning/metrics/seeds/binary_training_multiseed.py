import pandas as pd
import numpy as np
import os
from sklearn.model_selection import cross_val_score, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score
import joblib
import json

SEEDS = [42, 123, 2024, 7, 99]
BASE_DIR = "binary_models_multiseed"
os.makedirs(BASE_DIR, exist_ok=True)

df = pd.read_csv("features_binary_final.csv")
groups = df["doc_id"]
X = df.drop(columns=["label", "doc_id"])
y = df["label"]

feature_order = X.columns.tolist()
with open(os.path.join(BASE_DIR, "feature_order.json"), "w") as f:
    json.dump(feature_order, f, indent=4)

print(f"Total samples : {len(df)}")
print(f"Distribution:\n{y.value_counts()}\n")


def make_classifiers(seed):
    return {
        "GNB": GaussianNB(),
        "SVM": LinearSVC(C=1.0, max_iter=2000, random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "XGB": XGBClassifier(n_estimators=200, eval_metric="logloss", random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=seed),
    }

def run_experiment(seed):
    print("\n" + "=" * 70)
    print(f"  SEED = {seed}")
    print("=" * 70)

    models_dir = os.path.join(BASE_DIR, f"seed_{seed}")
    os.makedirs(models_dir, exist_ok=True)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss.split(X, y, groups=groups))

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]
    X_temp = X.iloc[temp_idx]
    y_temp = y.iloc[temp_idx]
    groups_temp = groups.iloc[temp_idx]

    gss_temp = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_idx, test_idx = next(gss_temp.split(X_temp, y_temp, groups=groups_temp))

    X_val = X_temp.iloc[val_idx]
    y_val = y_temp.iloc[val_idx]
    X_test = X_temp.iloc[test_idx]
    y_test = y_temp.iloc[test_idx]

    train_docs = set(groups.iloc[train_idx])
    val_docs = set(groups_temp.iloc[val_idx])
    test_docs = set(groups_temp.iloc[test_idx])

    print("\nDocument overlap:")
    print(f"Train ∩ Val  : {len(train_docs & val_docs)}")
    print(f"Train ∩ Test : {len(train_docs & test_docs)}")
    print(f"Val   ∩ Test : {len(val_docs & test_docs)}")

    assert len(train_docs & val_docs) == 0
    assert len(train_docs & test_docs) == 0
    assert len(val_docs & test_docs) == 0

    print(f"Train : {len(X_train)} samples ({len(X_train)/len(df):.0%})")
    print(f"Val   : {len(X_val)} samples ({len(X_val)/len(df):.0%})")
    print(f"Test  : {len(X_test)} samples ({len(X_test)/len(df):.0%})\n")

    classifiers = make_classifiers(seed)
    results = {}
    best_f1, best_name, best_pipeline = 0, None, None

    for name, clf in classifiers.items():
        print(f"\n── {name} (seed {seed}) ──────────────────────────")
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
        groups_train = groups.iloc[train_idx]

        cv_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)

        cv = cross_val_score(
            pipeline,
            X_train,
            y_train,
            groups=groups_train,
            cv=cv_splitter,
            scoring="f1",
            n_jobs=-1,
        )
        pipeline.fit(X_train, y_train)

        y_val_pred = pipeline.predict(X_val)
        val_f1 = f1_score(y_val, y_val_pred)
        val_acc = accuracy_score(y_val, y_val_pred)
        print(f"Validation — F1 macro: {val_f1:.4f}  Accuracy: {val_acc:.4f}")
        print(classification_report(y_val, y_val_pred, target_names=["Human", "AI"]))

        y_test_pred = pipeline.predict(X_test)
        test_f1 = f1_score(y_test, y_test_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        print(f"Test — F1 macro: {test_f1:.4f}  Accuracy: {test_acc:.4f}")
        print(classification_report(y_test, y_test_pred, target_names=["Human", "AI"]))

        print("First 20 predictions vs reality:")
        print(f"{'Index':<8} {'True':>12} {'Predicted':>12} {'Correct':>8}")
        print("-" * 44)
        y_test_arr = np.array(y_test)
        for i in range(min(20, len(y_test_arr))):
            true_label = "Human" if y_test_arr[i] == 0 else "AI"
            pred_label = "Human" if y_test_pred[i] == 0 else "AI"
            correct = "✓" if y_test_arr[i] == y_test_pred[i] else "✗"
            print(f"{i:<8} {true_label:>12} {pred_label:>12} {correct:>8}")

        wrong = np.where(y_test != y_test_pred)[0]
        print(f"\nWrong: {len(wrong)}/{len(y_test_arr)} ({len(wrong)/len(y_test_arr):.2%})")

        results[name] = {
            "cv_f1": cv.mean(),
            "val_f1": val_f1,
            "val_acc": val_acc,
            "test_f1": test_f1,
            "test_acc": test_acc,
        }

        model_path = os.path.join(models_dir, f"model_{name}.joblib")
        joblib.dump(pipeline, model_path)
        print(f"Saved: {model_path}")

        if val_f1 > best_f1:
            best_f1, best_name, best_pipeline = val_f1, name, pipeline

    print(f"\nBest model for seed {seed} (by val F1): {best_name} ({best_f1:.4f})")
    joblib.dump(best_pipeline, os.path.join(models_dir, "best_model.joblib"))

    return results

rows = []
for seed in SEEDS:
    res = run_experiment(seed)
    for model_name, metrics in res.items():
        rows.append({"seed": seed, "model": model_name, **metrics})

all_results = pd.DataFrame(rows)
all_results.to_csv(os.path.join(BASE_DIR, "results_per_seed.csv"), index=False)

metrics = ["cv_f1", "val_f1", "val_acc", "test_f1", "test_acc"]
summary = all_results.groupby("model")[metrics].agg(["mean", "std"])
summary.to_csv(os.path.join(BASE_DIR, "results_summary.csv"))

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

print(f"\nPer-seed results saved to: {BASE_DIR}/results_per_seed.csv")
print(f"Summary saved to:          {BASE_DIR}/results_summary.csv")