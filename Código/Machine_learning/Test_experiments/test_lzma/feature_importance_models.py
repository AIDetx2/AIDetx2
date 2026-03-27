import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve
)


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


def get_scores(pipeline, X):
    """Get probability or decision function scores for ROC/PR curves."""
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    elif hasattr(clf, "decision_function"):
        return pipeline.decision_function(X)
    else:
        return None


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

MODELS_DIR = "models"

# ── 1. XGB built-in importance ────────────────────────────────────────────────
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
    print("model_XGB.joblib not found")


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
    print("model_SVM.joblib not found")


# ── 3. Permutation importance ─────────────────────────────────────────────────
print("\n── Permutation Importance ───────────────────────────")
models_to_check = ["XGB", "SVM", "MLP", "GNB"]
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


# ── 4. Aggregate permutation importance ──────────────────────────────────────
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

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "aggregate_importance": agg,
        **{f"importance_{name}": all_perm_scores[name] for name in all_perm_scores}
    }).sort_values("aggregate_importance", ascending=False)
    importance_df.to_csv("feature_importance.csv", index=False)
    print("\nSaved full importance table to feature_importance.csv")


# ── 5. AUROC and AUPRC for all models ────────────────────────────────────────
print("\n── AUROC and AUPRC ──────────────────────────────────")

all_model_names = ["GNB", "SVM", "KNN", "XGB", "MLP"]
auroc_results   = {}
auprc_results   = {}

# For ROC curve plot
fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
ax_roc.plot([0, 1], [0, 1], 'k--', label='Random')

# For PR curve plot
fig_pr, ax_pr = plt.subplots(figsize=(8, 6))
baseline_pr = y_test.mean()
ax_pr.axhline(y=baseline_pr, color='k', linestyle='--',
              label=f'Random ({baseline_pr:.2f})')

for name in all_model_names:
    path = f"model_{name}.joblib"
    try:
        pipeline = joblib.load(path)
    except FileNotFoundError:
        print(f"[SKIP] {path} not found")
        continue

    scores = get_scores(pipeline, X_test)
    if scores is None:
        print(f"[SKIP] {name} — no probability/decision function available")
        continue

    # AUROC
    auroc = roc_auc_score(y_test, scores)
    auroc_results[name] = auroc

    # AUPRC
    auprc = average_precision_score(y_test, scores)
    auprc_results[name] = auprc

    print(f"{name:6s}  AUROC: {auroc:.4f}  |  AUPRC: {auprc:.4f}")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, scores)
    ax_roc.plot(fpr, tpr, label=f"{name} (AUC={auroc:.3f})")

    # PR curve
    precision, recall, _ = precision_recall_curve(y_test, scores)
    ax_pr.plot(recall, precision, label=f"{name} (AP={auprc:.3f})")

# Finalize ROC plot
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curves — All Models")
ax_roc.legend(loc="lower right")
plt.tight_layout()
fig_roc.savefig("roc_curves.png", dpi=150)
plt.close(fig_roc)
print("Saved: roc_curves.png")

# Finalize PR plot
ax_pr.set_xlabel("Recall")
ax_pr.set_ylabel("Precision")
ax_pr.set_title("Precision-Recall Curves — All Models")
ax_pr.legend(loc="upper right")
plt.tight_layout()
fig_pr.savefig("pr_curves.png", dpi=150)
plt.close(fig_pr)
print("Saved: pr_curves.png")

# Save summary to CSV
metrics_df = pd.DataFrame({
    "model":  list(auroc_results.keys()),
    "AUROC":  list(auroc_results.values()),
    "AUPRC":  list(auprc_results.values()),
}).sort_values("AUROC", ascending=False)
metrics_df.to_csv("model_metrics.csv", index=False)
print("\nSaved: model_metrics.csv")
print(metrics_df.to_string(index=False))


# ── 6. Univariate correlation ─────────────────────────────────────────────────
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