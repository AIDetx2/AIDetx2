import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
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

MODELS_DIR = "ai_models"
os.makedirs(MODELS_DIR, exist_ok=True)
print(f"Models will be saved to: {MODELS_DIR}/")

# ── Load features ─────────────────────────────────────────────────────────────
df = pd.read_csv("features_ai.csv")
X  = df.drop(columns=["label"])
y  = df["label"]

print(f"Total samples : {len(df)}")
print(f"Distribution:\n{y.value_counts()}\n")

# ── Encode labels ─────────────────────────────────────────────────────────────
le = LabelEncoder()
y_encoded = le.fit_transform(y)
joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.joblib"))
print(f"Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}\n")

# ── 80 / 10 / 10 split ───────────────────────────────────────────────────────
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

print(f"Train : {len(X_train)} samples ({len(X_train)/len(df):.0%})")
print(f"Val   : {len(X_val)} samples ({len(X_val)/len(df):.0%})")
print(f"Test  : {len(X_test)} samples ({len(X_test)/len(df):.0%})\n")

# ── Classifiers ───────────────────────────────────────────────────────────────
classifiers = {
    "GNB": GaussianNB(),
    "SVM": LinearSVC(C=1.0, max_iter=2000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "XGB": XGBClassifier(n_estimators=200, eval_metric="mlogloss", random_state=42),
    "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42),
}

results = {}
best_f1, best_name, best_pipeline = 0, None, None

for name, clf in classifiers.items():
    print(f"\n── {name} ──────────────────────────")
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler",  StandardScaler()),
        ("clf",     clf),
    ])

    # Cross-validate on training set
    cv = cross_val_score(
        pipeline, X_train, y_train,
        cv=5, scoring="f1_macro", n_jobs=-1
    )
    print(f"CV F1 macro (train): {cv.mean():.4f} +/- {cv.std():.4f}")

    pipeline.fit(X_train, y_train)

    # ── Validation set ────────────────────────────────────────────
    y_val_pred = pipeline.predict(X_val)
    val_f1     = f1_score(y_val, y_val_pred, average="macro")
    val_acc    = accuracy_score(y_val, y_val_pred)
    print(f"Validation — F1 macro: {val_f1:.4f}  Accuracy: {val_acc:.4f}")
    print(classification_report(y_val, y_val_pred, target_names=le.classes_))

    # ── Test set ──────────────────────────────────────────────────
    y_test_pred = pipeline.predict(X_test)
    test_f1     = f1_score(y_test, y_test_pred, average="macro")
    test_acc    = accuracy_score(y_test, y_test_pred)
    print(f"Test — F1 macro: {test_f1:.4f}  Accuracy: {test_acc:.4f}")
    print(classification_report(y_test, y_test_pred, target_names=le.classes_))

    # ── First 20 predictions vs reality ──────────────────────────
    print("First 20 predictions vs reality:")
    print(f"{'Index':<8} {'True':>12} {'Predicted':>12} {'Correct':>8}")
    print("-" * 44)
    for i in range(min(20, len(y_test))):
        true_label = le.inverse_transform([y_test[i]])[0]
        pred_label = le.inverse_transform([y_test_pred[i]])[0]
        correct    = "✓" if y_test[i] == y_test_pred[i] else "✗"
        print(f"{i:<8} {true_label:>12} {pred_label:>12} {correct:>8}")

    wrong = np.where(y_test != y_test_pred)[0]
    print(f"\nWrong: {len(wrong)}/{len(y_test)} ({len(wrong)/len(y_test):.2%})")

    results[name] = {
        "cv_f1_mean": cv.mean(),
        "cv_f1_std":  cv.std(),
        "val_f1":     val_f1,
        "val_acc":    val_acc,
        "test_f1":    test_f1,
        "test_acc":   test_acc,
    }

    model_path = os.path.join(MODELS_DIR, f"model_{name}.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Saved: {model_path}")

    # Best model selected by validation F1
    if val_f1 > best_f1:
        best_f1, best_name, best_pipeline = val_f1, name, pipeline

# ── Summary ───────────────────────────────────────────────────────────────────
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

print(f"\nBest model (by val F1): {best_name} ({best_f1:.4f})")
best_path = os.path.join(MODELS_DIR, "best_model.joblib")
joblib.dump(best_pipeline, best_path)
print(f"Best model saved: {best_path}")