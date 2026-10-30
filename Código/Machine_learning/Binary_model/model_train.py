import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, cross_val_score,  GroupShuffleSplit,  StratifiedGroupKFold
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
import time

MODELS_DIR = "binary_models_lol"
os.makedirs(MODELS_DIR, exist_ok=True)
print(f"Models will be saved to: {MODELS_DIR}/")

df = pd.read_csv("features_binary_final.csv")

""" X = df.drop(columns=["label"])
y = df["label"] """

groups = df["doc_id"]

#X = df.drop(columns=["label", "doc_id", "model"])
X = df.drop(columns=["label", "doc_id"])
y = df["label"]


feature_order = X.columns.tolist()

with open(os.path.join(MODELS_DIR, "feature_order.json"), "w") as f:
    json.dump(feature_order, f, indent=4)

print("Feature order saved:")
print(feature_order)

print(f"Total samples : {len(df)}")
print(f"Distribution:\n{y.value_counts()}\n")


# 70 / 15 / 15 split

gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=42
)

train_idx, temp_idx = next(
    gss.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]

X_temp = X.iloc[temp_idx]
y_temp = y.iloc[temp_idx]

groups_temp = groups.iloc[temp_idx]

gss_temp = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    gss_temp.split(X_temp, y_temp, groups=groups_temp)
)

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

classifiers = {
    "XGB": XGBClassifier(
        n_estimators=400,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.7,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    ),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        alpha=0.001,
        batch_size=256,
        learning_rate="constant",
        learning_rate_init=0.001,
        max_iter=300,
        random_state=42
    ),
}

""" classifiers = { 
    "GNB": GaussianNB(), 
    "SVM": LinearSVC(C=1.0, max_iter=2000), 
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "XGB": XGBClassifier(n_estimators=200, eval_metric="logloss"), 
    "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42), 
} """

results = {}
best_f1, best_name, best_pipeline = 0, None, None

for name, clf in classifiers.items():
    print(f"\n── {name} ──────────────────────────")
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler",  StandardScaler()),
        ("clf",     clf),
    ])
    groups_train = groups.iloc[train_idx]

    cv_splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_start_time = time.perf_counter()

    cv = cross_val_score(
        pipeline,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv_splitter,
        scoring="f1",
        n_jobs=-1
    )

    cv_end_time = time.perf_counter() - cv_start_time
    #cv = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)

    train_start = time.perf_counter()

    pipeline.fit(X_train, y_train)

    train_time = time.perf_counter() - train_start

    print(f"Cross-validation time: {cv_end_time:.2f} seconds "
          f"({cv_end_time / 60:.2f} minutes)")
    print(f"Final training time:   {train_time:.2f} seconds "
          f"({train_time / 60:.2f} minutes)")

    y_val_pred = pipeline.predict(X_val)
    val_f1     = f1_score(y_val, y_val_pred)
    val_acc    = accuracy_score(y_val, y_val_pred)
    print(f"Validation — F1 macro: {val_f1:.4f}  Accuracy: {val_acc:.4f}")
    print(classification_report(y_val, y_val_pred, target_names=["Human", "AI"]))

    y_test_pred = pipeline.predict(X_test)
    test_f1     = f1_score(y_test, y_test_pred)
    test_acc    = accuracy_score(y_test, y_test_pred)
    print(f"Test — F1 macro: {test_f1:.4f}  Accuracy: {test_acc:.4f}")
    print(classification_report(y_test, y_test_pred, target_names=["Human", "AI"]))

    print("First 20 predictions vs reality:")
    print(f"{'Index':<8} {'True':>12} {'Predicted':>12} {'Correct':>8}")
    print("-" * 44)
    y_test_arr = np.array(y_test)
    for i in range(min(20, len(y_test_arr))):
        true_label = "Human" if y_test_arr[i] == 0 else "AI"
        pred_label = "Human" if y_test_pred[i] == 0 else "AI"
        correct    = "✓" if y_test_arr[i] == y_test_pred[i] else "✗"
        print(f"{i:<8} {true_label:>12} {pred_label:>12} {correct:>8}")

    wrong = np.where(y_test != y_test_pred)[0]
    print(f"\nWrong: {len(wrong)}/{len(y_test_arr)} ({len(wrong)/len(y_test_arr):.2%})")

    results[name] = {
        "cv_f1_mean": cv.mean(),
        "cv_f1_std":  cv.std(),
        "val_f1":     val_f1,
        "val_acc":    val_acc,
        "test_f1":    test_f1,
        "test_acc":   test_acc,
        "cv_time_sec":    cv_end_time,
        "train_time_sec": train_time
    }

    model_path = os.path.join(MODELS_DIR, f"model_{name}.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Saved: {model_path}")

    if val_f1 > best_f1:
        best_f1, best_name, best_pipeline = val_f1, name, pipeline

print("\n══ SUMMARY ══════════════════════════════════════════")
print(
    f"{'Model':<8} {'CV F1':>8} {'Val F1':>8} {'Test F1':>8} "
    f"{'CV Time (min)':>15} {'Train Time (min)':>18}"
)
print("-" * 80)
for name, res in sorted(results.items(), key=lambda x: x[1]["val_f1"], reverse=True):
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

print(f"\nBest model (by val F1): {best_name} ({best_f1:.4f})")
best_path = os.path.join(MODELS_DIR, "best_model.joblib")
joblib.dump(best_pipeline, best_path)
print(f"Best model saved: {best_path}")