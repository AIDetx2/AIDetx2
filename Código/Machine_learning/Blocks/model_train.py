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
import matplotlib.pyplot as plt
from collections import Counter

# ── CONFIG ────────────────────────────────────────────────────────────────
MODELS_DIR = "binary_models"
os.makedirs(MODELS_DIR, exist_ok=True)

BLOCK_SIZES = [50, 100, 200, 500]

print(f"Models will be saved to: {MODELS_DIR}/")

# ── LOAD DATASETS ─────────────────────────────────────────────────────────
df_train = pd.read_csv("features_train.csv")
df_val   = pd.read_csv("features_val.csv")

X_train = df_train.drop(columns=["label"])
y_train = df_train["label"]

X_val = df_val.drop(columns=["label"])
y_val = df_val["label"]

print(f"Train : {len(X_train)}")
print(f"Val   : {len(X_val)}")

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

    # Cross-validation on training
    cv = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)

    pipeline.fit(X_train, y_train)

    # ── VALIDATION ────────────────────────────────────────────────────────
    y_val_pred = pipeline.predict(X_val)
    val_f1     = f1_score(y_val, y_val_pred)
    val_acc    = accuracy_score(y_val, y_val_pred)

    print(f"Validation — F1: {val_f1:.4f} | Acc: {val_acc:.4f}")
    print(classification_report(y_val, y_val_pred, target_names=["Human", "AI"]))

    # Store results
    results[name] = {
        "cv_f1_mean": cv.mean(),
        "cv_f1_std":  cv.std(),
        "val_f1":     val_f1,
        "val_acc":    val_acc,
    }

    # Save model
    model_path = os.path.join(MODELS_DIR, f"model_{name}.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Saved: {model_path}")

    # Track best model
    if val_f1 > best_f1:
        best_f1, best_name, best_pipeline = val_f1, name, pipeline


# ── SUMMARY ───────────────────────────────────────────────────────────────
print("\n══ SUMMARY ══════════════════════════════════════════")
print(f"{'Model':<8} {'CV F1':>8} {'Val F1':>8} {'Val Acc':>8}")
print("-" * 45)

for name, res in sorted(results.items(), key=lambda x: x[1]["val_f1"], reverse=True):
    print(
        f"{name:<8} "
        f"{res['cv_f1_mean']:>8.4f} "
        f"{res['val_f1']:>8.4f} "
        f"{res['val_acc']:>8.4f}"
    )

print(f"\nBest model: {best_name} ({best_f1:.4f})")

# ── SAVE BEST MODEL ───────────────────────────────────────────────────────
best_path = os.path.join(MODELS_DIR, "best_model.joblib")
joblib.dump(best_pipeline, best_path)
print(f"Best model saved: {best_path}")


# ── TEST BEST MODEL ACROSS BLOCK SIZES ────────────────────────────────────
print(f"\nUsing BEST model: {best_name}")
print("\n══ TESTING BEST MODEL ACROSS BLOCK SIZES ═════════════════════")

f1_scores = []
acc_scores = []
valid_sizes = []

for size in BLOCK_SIZES:
    filename = f"features_test_{size}.csv"

    if not os.path.exists(filename):
        print(f"Skipping {filename} (not found)")
        continue

    df_test = pd.read_csv(filename)

    drop_cols = ["label"]
    if "doc_id" in df_test.columns:
        drop_cols.append("doc_id")

    X_test = df_test.drop(columns=drop_cols)
    y_test = df_test["label"]

    y_pred = best_pipeline.predict(X_test)

    # ── DOCUMENT-LEVEL EVALUATION ────────────────────────────────────────
    if "doc_id" in df_test.columns:
        df_test["pred"] = y_pred

        y_true_doc = []
        y_pred_doc = []

        for doc_id, group in df_test.groupby("doc_id"):
            true_label = group["label"].iloc[0]
            pred_label = Counter(group["pred"]).most_common(1)[0][0]

            y_true_doc.append(true_label)
            y_pred_doc.append(pred_label)

        f1 = f1_score(y_true_doc, y_pred_doc)
        acc = accuracy_score(y_true_doc, y_pred_doc)
    else:
        f1 = f1_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)

    f1_scores.append(f1)
    acc_scores.append(acc)
    valid_sizes.append(size)

    print(f"Block Size {size} → F1: {f1:.4f}, Acc: {acc:.4f}")


# ── PLOT RESULTS ─────────────────────────────────────────────────────────
plt.figure()

plt.plot(valid_sizes, f1_scores, marker='o', label="F1 Score")
plt.plot(valid_sizes, acc_scores, marker='o', label="Accuracy")

plt.xlabel("Block Size (words)")
plt.ylabel("Score")
plt.title(f"Performance vs Text Size ({best_name})")
plt.legend()

plt.grid()
plt.savefig("performance_vs_block_size.png")
plt.show()