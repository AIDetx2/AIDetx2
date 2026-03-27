import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')  # needed for cluster — no display
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
import math

def plot_top_features(feature_names, scores, title, top_n=20, filename=None):
    indices = np.argsort(scores)[-top_n:]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(indices)), scores[indices])
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel("Importance")
    ax.set_title(title)
    plt.tight_layout()
    fname = filename or f"{title.replace(' ', '_')}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Saved: {fname}")


# ── Load features ─────────────────────────────────────────────────────────────
df = pd.read_csv("features_50k.csv")
X  = df.drop(columns=["label"])
y  = df["label"]

feature_names = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Features: {len(feature_names)}")
print(f"Test samples: {len(X_test)}")


# ── 1. XGB built-in importance (fastest) ─────────────────────────────────────
print("\n── XGB Built-in Importance ──────────────────────────")
try:
    xgb_pipeline = joblib.load("model_XGB.joblib")
    xgb_clf      = xgb_pipeline.named_steps["clf"]
    scores       = xgb_clf.feature_importances_

    plot_top_features(feature_names, scores, "XGB Feature Importance")

    top = np.argsort(scores)[::-1][:20]
    print(f"{'Rank':<6} {'Feature':<40} {'Score':>10}")
    print("-" * 58)
    for rank, idx in enumerate(top, 1):
        print(f"{rank:<6} {feature_names[idx]:<40} {scores[idx]:>10.4f}")

except FileNotFoundError:
    print("[SKIP] model_XGB.joblib not found")


# ── 2. SVM coefficient magnitudes ────────────────────────────────────────────
print("\n── SVM Coefficient Magnitude ────────────────────────")
try:
    svm_pipeline = joblib.load("model_SVM.joblib")
    svm_clf      = svm_pipeline.named_steps["clf"]
    coefs        = np.abs(svm_clf.coef_[0])

    plot_top_features(feature_names, coefs, "SVM Feature Importance")

    top = np.argsort(coefs)[::-1][:20]
    print(f"{'Rank':<6} {'Feature':<40} {'|Coef|':>10}")
    print("-" * 58)
    for rank, idx in enumerate(top, 1):
        print(f"{rank:<6} {feature_names[idx]:<40} {coefs[idx]:>10.4f}")

except FileNotFoundError:
    print("[SKIP] model_SVM.joblib not found")


# ── 3. Permutation importance (model-agnostic, most reliable) ─────────────────
print("\n── Permutation Importance ───────────────────────────")

models_to_check = ["XGB", "SVM", "MLP", "GNB"]#Missing KNN but it takes too long to compute, and it's not a top performer anyway

all_perm_scores = {}

for name in models_to_check:
    path = f"model_{name}.joblib"
    try:
        pipeline = joblib.load(path)
    except FileNotFoundError:
        print(f"[SKIP] {path} not found")
        continue

    print(f"\nComputing permutation importance for {name}...")
    result = permutation_importance(
        pipeline, X_test, y_test,
        n_repeats=10,
        random_state=42,
        scoring="f1",
        n_jobs=-1
    )

    scores = result.importances_mean
    all_perm_scores[name] = scores

    plot_top_features(
        feature_names, scores,
        f"{name} Permutation Importance",
        filename=f"perm_importance_{name}.png"
    )

    top = np.argsort(scores)[::-1][:20]
    print(f"{'Rank':<6} {'Feature':<40} {'Mean F1 Drop':>12}")
    print("-" * 60)
    for rank, idx in enumerate(top, 1):
        print(f"{rank:<6} {feature_names[idx]:<40} {scores[idx]:>12.4f}")


# ── 4. Aggregate permutation importance across all models ────────────────────
if len(all_perm_scores) > 1:
    print("\n── Aggregate Importance (mean across all models) ────")
    agg = np.mean(list(all_perm_scores.values()), axis=0)

    plot_top_features(
        feature_names, agg,
        "Aggregate Permutation Importance",
        filename="perm_importance_aggregate.png"
    )

    top = np.argsort(agg)[::-1][:20]
    print(f"{'Rank':<6} {'Feature':<40} {'Avg F1 Drop':>11}")
    print("-" * 59)
    for rank, idx in enumerate(top, 1):
        print(f"{rank:<6} {feature_names[idx]:<40} {agg[idx]:>11.4f}")

    # Save to CSV for thesis
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "aggregate_importance": agg,
        **{f"importance_{name}": all_perm_scores[name] for name in all_perm_scores}
    }).sort_values("aggregate_importance", ascending=False)

    importance_df.to_csv("feature_importance.csv", index=False)
    print("\nSaved full importance table to feature_importance.csv")


# ── 5. Univariate correlation (quick sanity check) ───────────────────────────
print("\n── Univariate Correlation with Label ────────────────")
correlations = X.corrwith(y).abs().sort_values(ascending=False)
print("\nTop 20 features most correlated with label:")
print(correlations.head(20).to_string())

plot_top_features(
    list(correlations.index),
    correlations.values,
    "Feature Correlation with Label",
    filename="feature_correlation.png"
)

correlations.to_csv("feature_correlation.csv", header=["abs_correlation"])
print("Saved to feature_correlation.csv")