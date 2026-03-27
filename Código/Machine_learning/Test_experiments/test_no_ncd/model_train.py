import pandas as pd
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report,accuracy_score,f1_score
import joblib

MODELS_DIR = "test_no_ncd"
os.makedirs(MODELS_DIR, exist_ok=True)
print(f"Models will be saved to: {MODELS_DIR}/")

# ── Load features ─────────────────────────────────────────────────────────────
df = pd.read_csv("features_4.csv")
X  = df.drop(columns=["label"])
y  = df["label"]

print(f"Total samples : {len(df)}")
print(f"Features      : {X.shape[1]}")
print(f"Class distribution:\n{y.value_counts()}\n")

# ── 80 / 10 / 10 split ───────────────────────────────────────────────────────
# Step 1: split off 20% for val+test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Step 2: split the 20% equally into val and test (10% each)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

print(f"Train : {len(X_train)} samples ({len(X_train)/len(df):.0%})")
print(f"Val   : {len(X_val)} samples ({len(X_val)/len(df):.0%})")
print(f"Test  : {len(X_test)} samples ({len(X_test)/len(df):.0%})\n")

# ── Train all classifiers ─────────────────────────────────────────────────────
classifiers = {
    "GNB": GaussianNB(),
    "SVM": LinearSVC(C=1.0, max_iter=2000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "XGB": XGBClassifier(n_estimators=200, eval_metric="logloss", random_state=42),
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
    cv = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)
    print(f"CV F1 (train): {cv.mean():.4f} +/- {cv.std():.4f}")

    # Train on full training set
    pipeline.fit(X_train, y_train)

    # Evaluate on validation set
    y_val_pred = pipeline.predict(X_val)
    print(f"\nValidation set results:")
    print(classification_report(y_val, y_val_pred, target_names=["Human", "AI"]))

    # Evaluate on test set (final evaluation — only look at this once)
    y_test_pred = pipeline.predict(X_test)
    print(f"Test set results:")
    print(classification_report(y_test, y_test_pred, target_names=["Human", "AI"]))

    # Track by validation F1 (not test — avoids overfitting to test)
    val_f1 = f1_score(y_val, y_val_pred)
    val_acc    = accuracy_score(y_val, y_val_pred)
    print(f"Validation — F1: {val_f1:.4f}  Accuracy: {val_acc:.4f}")
    print(classification_report(y_val, y_val_pred, target_names=["Human", "AI"]))

    # ── Test set ──────────────────────────────────────────────────────
    y_test_pred = pipeline.predict(X_test)
    test_f1     = f1_score(y_test, y_test_pred)
    test_acc    = accuracy_score(y_test, y_test_pred)
    print(f"Test — F1: {test_f1:.4f}  Accuracy: {test_acc:.4f}")
    print(classification_report(y_test, y_test_pred, target_names=["Human", "AI"]))

    results[name] = {
        "cv_f1_mean":  cv.mean(),
        "cv_f1_std":   cv.std(),
        "val_f1":      val_f1,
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
print("\n══ SUMMARY ══════════════════════════════════════════════")
print(f"{'Model':<8} {'CV F1':>8} {'Val F1':>8} {'Val Acc':>8} {'Test F1':>9} {'Test Acc':>9}")
print("-" * 45)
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