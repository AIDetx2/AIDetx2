""" import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
from sklearn.impute import SimpleImputer
import joblib
import json
import os

from feature_extractor import FeatureExtractor

# ── Classifier definitions ────────────────────────────────────────────────────
classifiers = {
    "GNB": GaussianNB(),
    "SVM": LinearSVC(C=1.0, max_iter=2000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "XGB": XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric="logloss"),
    "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42),
}

# ── Load precomputed features ─────────────────────────────────────────────────
df = pd.read_csv("features.csv")   # ← just load the file, no extraction
X  = df.drop(columns=["label"])
y  = df["label"]

# ── 2. Extract features (with cache) ─────────────────────────────────────────
if os.path.exists("features.csv"):
    print("Loading cached features...")
    df = pd.read_csv("features.csv")
else:
    print("Extracting features...")
    extractor = FeatureExtractor()
    df = extractor.extract_dataframe(texts, labels)
    df.to_csv("features.csv", index=False)
    joblib.dump(extractor, "extractor.joblib")

print(f"Feature matrix: {df.shape}")

# ── 3. Train / test split ─────────────────────────────────────────────────────
X = df.drop(columns=["label"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ── 4. Train and evaluate all classifiers ────────────────────────────────────
results = {}
best_f1 = 0
best_name = None
best_pipeline = None

for name, clf in classifiers.items():
    print(f"\n── {name} ──────────────────────────")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler",  StandardScaler()),
        ("clf",     clf),
    ])

    # Cross-validation on training set
    cv = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)
    print(f"CV F1: {cv.mean():.4f} +/- {cv.std():.4f}")

    # Train on full training set and evaluate on test set
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    report = classification_report(y_test, y_pred, target_names=["Human", "AI"])
    print(report)

    results[name] = {
        "cv_f1_mean": cv.mean(),
        "cv_f1_std":  cv.std(),
        "report":     report,
    }

    # Save each model individually
    joblib.dump(pipeline, f"model_{name}.joblib")

    # Track best model by CV F1
    if cv.mean() > best_f1:
        best_f1   = cv.mean()
        best_name = name
        best_pipeline = pipeline

# ── 5. Summary ────────────────────────────────────────────────────────────────
print("\n══ SUMMARY ══════════════════════════════")
for name, res in sorted(results.items(), key=lambda x: x[1]["cv_f1_mean"], reverse=True):
    print(f"{name:6s}  CV F1: {res['cv_f1_mean']:.4f} +/- {res['cv_f1_std']:.4f}")

print(f"\nBest model: {best_name} (CV F1: {best_f1:.4f})")

# ── 6. Save best model ────────────────────────────────────────────────────────
#joblib.dump(best_pipeline, "best_model.joblib")
#print(f"Best model saved as best_model.joblib") """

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
from sklearn.metrics import classification_report
import joblib

MODELS_DIR = "test_no_ncd"
os.makedirs(MODELS_DIR, exist_ok=True)
print(f"Models will be saved to: {MODELS_DIR}/")

# ── Load precomputed features ─────────────────────────────────────────────────
df = pd.read_csv("features_4.csv")   # ← just load the file, no extraction
X  = df.drop(columns=["label"])
y  = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ── Train all classifiers ─────────────────────────────────────────────────────
classifiers = {
    "GNB": GaussianNB(),
    "SVM": LinearSVC(C=1.0, max_iter=2000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "XGB": XGBClassifier(n_estimators=200, eval_metric="logloss"),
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
    cv = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print(f"CV F1: {cv.mean():.4f} +/- {cv.std():.4f}")
    print(classification_report(y_test, y_pred, target_names=["Human", "AI"]))

    results[name] = {"cv_f1_mean": cv.mean(), "cv_f1_std": cv.std()}
    #joblib.dump(pipeline, f"model_{name}.joblib")

    model_path = os.path.join(MODELS_DIR, f"model_{name}.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Saved: {model_path}")

    if cv.mean() > best_f1:
        best_f1, best_name, best_pipeline = cv.mean(), name, pipeline

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n══ SUMMARY ══════════════════════════════")
for name, res in sorted(results.items(), key=lambda x: x[1]["cv_f1_mean"], reverse=True):
    print(f"{name:6s}  CV F1: {res['cv_f1_mean']:.4f} +/- {res['cv_f1_std']:.4f}")

print(f"\nBest model: {best_name} (CV F1: {best_f1:.4f})")
#joblib.dump(best_pipeline, "best_model.joblib")
best_path = os.path.join(MODELS_DIR, "best_model.joblib")
joblib.dump(best_pipeline, best_path)
print(f"Best model saved: {best_path}")