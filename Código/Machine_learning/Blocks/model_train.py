import pandas as pd
import numpy as np
import os
from sklearn.model_selection import cross_val_score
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

# ── CONFIG ────────────────────────────────────────────────────────────────
MODELS_DIR = "binary_models"
os.makedirs(MODELS_DIR, exist_ok=True)

print(f"Models will be saved to: {MODELS_DIR}/")

# ── LOAD DATASETS (NO SPLIT HERE!) ─────────────────────────────────────────
df_train = pd.read_csv("features_train.csv")
df_val   = pd.read_csv("features_val.csv")
df_test  = pd.read_csv("features_test.csv")

X_train = df_train.drop(columns=["label"])
y_train = df_train["label"]

X_val = df_val.drop(columns=["label"])
y_val = df_val["label"]

X_test = df_test.drop(columns=["label"])
y_test = df_test["label"]

print(f"Train : {len(X_train)}")
print(f"Val   : {len(X_val)}")
print(f"Test  : {len(X_test)}\n")

# ── MODELS ────────────────────────────────────────────────────────────────
classifiers = {
    "GNB": GaussianNB(),
    "SVM": LinearSVC(C=1.0, max_iter=2000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "XGB": XGBClassifier(n_estimators=200, eval_metric="logloss"),
    "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42),
}

results = {}
best_f1, best_name, best_pipeline = 0, None, None

# ── TRAIN LOOP ─────────────────────────────────────────────────────────────
for name, clf in classifiers.items():
    print(f"\n── {name} ──────────────────────────")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler",  StandardScaler()),
        ("clf",     clf),
    ])

    # Cross-validation ONLY on training set
    cv = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)

    pipeline.fit(X_train, y_train)

    # ── VALIDATION ────────────────────────────────────────────────────────
    y_val_pred = pipeline.predict(X_val)
    val_f1     = f1_score(y_val, y_val_pred)
    val_acc    = accuracy_score(y_val, y_val_pred)

    print(f"Validation — F1: {val_f1:.4f} | Acc: {val_acc:.4f}")
    print(classification_report(y_val, y_val_pred, target_names=["Human", "AI"]))

    # ── TEST ─────────────────────────────────────────────────────────────
    y_test_pred = pipeline.predict(X_test)
    test_f1     = f1_score(y_test, y_test_pred)
    test_acc    = accuracy_score(y_test, y_test_pred)

    print(f"Test — F1: {test_f1:.4f} | Acc: {test_acc:.4f}")
    print(classification_report(y_test, y_test_pred, target_names=["Human", "AI"]))

    # ── DEBUG OUTPUT ─────────────────────────────────────────────────────
    print("First 20 predictions vs reality:")
    print(f"{'Index':<8} {'True':>12} {'Predicted':>12} {'Correct':>8}")
    print("-" * 44)

    y_test_arr = np.array(y_test)

    for i in range(min(20, len(y_test_arr))):
        true_label = "Human" if y_test_arr[i] == 0 else "AI"
        pred_label = "Human" if y_test_pred[i] == 0 else "AI"
        correct    = "✓" if y_test_arr[i] == y_test_pred[i] else "✗"
        print(f"{i:<8} {true_label:>12} {pred_label:>12} {correct:>8}")

    wrong = np.where(y_test_arr != y_test_pred)[0]
    print(f"\nWrong: {len(wrong)}/{len(y_test_arr)} ({len(wrong)/len(y_test_arr):.2%})")

    # ── STORE RESULTS ────────────────────────────────────────────────────
    results[name] = {
        "cv_f1_mean": cv.mean(),
        "cv_f1_std":  cv.std(),
        "val_f1":     val_f1,
        "val_acc":    val_acc,
        "test_f1":    test_f1,
        "test_acc":   test_acc,
    }

    # Save model
    model_path = os.path.join(MODELS_DIR, f"model_{name}.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Saved: {model_path}")

    # Best model (based on validation)
    if val_f1 > best_f1:
        best_f1, best_name, best_pipeline = val_f1, name, pipeline


# ── SUMMARY ───────────────────────────────────────────────────────────────
print("\n══ SUMMARY ══════════════════════════════════════════")
print(f"{'Model':<8} {'CV F1':>8} {'Val F1':>8} {'Val Acc':>8} {'Test F1':>8} {'Test Acc':>9}")
print("-" * 55)

for name, res in sorted(results.items(), key=lambda x: x[1]["val_f1"], reverse=True):
    print(
        f"{name:<8} "
        f"{res['cv_f1_mean']:>8.4f} "
        f"{res['val_f1']:>8.4f} "
        f"{res['val_acc']:>8.4f} "
        f"{res['test_f1']:>8.4f} "
        f"{res['test_acc']:>9.4f}"
    )

print(f"\nBest model: {best_name} ({best_f1:.4f})")

best_path = os.path.join(MODELS_DIR, "best_model.joblib")
joblib.dump(best_pipeline, best_path)

print(f"Best model saved: {best_path}")