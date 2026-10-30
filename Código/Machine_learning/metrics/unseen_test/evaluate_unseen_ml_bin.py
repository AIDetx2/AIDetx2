import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

MODEL_PATH = "../../Binary_model/binary_models_hyperparam_tuning_final/model_MLP.joblib"
NEW_DATA_CSV = "domain_shift_features.csv"                
EXPERIMENT_NAME = "Unseen Experiment"        
LABEL_COL = "label"
TEXT_COL = "text"  
DROP_COLS = ["label","doc_id","text"]
N_BOOTSTRAP = 2000
RANDOM_STATE = 42


def bootstrap_ci(y_true, y_pred, metric_fn, n_bootstrap=2000, ci=95, random_state=42):
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    scores = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        try:
            scores.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception:
            continue

    lower = np.percentile(scores, (100 - ci) / 2)
    upper = np.percentile(scores, 100 - (100 - ci) / 2)
    return lower, upper


if __name__ == "__main__":
    print(f"Loading model: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)

    df = pd.read_csv(NEW_DATA_CSV)
    y_true = df[LABEL_COL].values

    drop_cols = [c for c in DROP_COLS if c in df.columns]
    X = df.drop(columns=drop_cols)

    text_available = TEXT_COL in X.columns
    if text_available:
        texts = X[TEXT_COL].values
        X = X.drop(columns=[TEXT_COL])
    else:
        texts = None

    n = len(df)
    print(f"\n══ {EXPERIMENT_NAME} ══")
    print(f"Sample size: {n}")
    print(f"Label distribution: {dict(pd.Series(y_true).value_counts())}")

    if n < 20:
        print("\n⚠ NOTE: sample size is small. Treat results as exploratory/qualitative, "
              "not as a robust quantitative benchmark. Report raw counts alongside any percentage.")

    y_pred = model.predict(X)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)

        prob_human = probabilities[:, 0]
        prob_ai = probabilities[:, 1]

        confidence = np.max(probabilities, axis=1)
    else:
        print("\n⚠ Model does not support predict_proba().")
        prob_human = np.full(n, np.nan)
        prob_ai = np.full(n, np.nan)
        confidence = np.full(n, np.nan)

    correct = int(np.sum(y_true == y_pred))
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(f"\nAccuracy: {correct}/{n} ({acc:.1%})")
    print(f"F1-score: {f1:.4f}")

    acc_lo, acc_hi = bootstrap_ci(y_true, y_pred, accuracy_score, N_BOOTSTRAP, random_state=RANDOM_STATE)
    f1_lo, f1_hi = bootstrap_ci(
        y_true, y_pred, lambda yt, yp: f1_score(yt, yp, zero_division=0), N_BOOTSTRAP, random_state=RANDOM_STATE
    )
    print(f"Accuracy 95% CI (bootstrap, n={N_BOOTSTRAP}): [{acc_lo:.1%}, {acc_hi:.1%}]")
    print(f"F1-score 95% CI (bootstrap, n={N_BOOTSTRAP}): [{f1_lo:.4f}, {f1_hi:.4f}]")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print("\nConfusion Matrix (rows=true, cols=predicted; 0=Human, 1=AI):")
    print(pd.DataFrame(cm, index=["True Human", "True AI"], columns=["Pred Human", "Pred AI"]))

    wrong_idx = np.where(y_true != y_pred)[0]
    print(f"\nMisclassified: {len(wrong_idx)}/{n}")

    if len(wrong_idx) > 0:
        print("\nMisclassified examples:")
        for i in wrong_idx:
            true_label = "Human" if y_true[i] == 0 else "AI"
            pred_label = "Human" if y_pred[i] == 0 else "AI"
            snippet = f" | text: {str(texts[i])[:100]}..." if text_available else ""
            print(f"  [{i}] true={true_label:5s} pred={pred_label:5s}{snippet}")

    predictions_df = pd.DataFrame({
        "true_label": y_true,
        "predicted_label": y_pred,
        "confidence": confidence,
        "prob_human": prob_human,
        "prob_ai": prob_ai,
    })

    if "doc_id" in df.columns:
        predictions_df.insert(0, "doc_id", df["doc_id"].values)

    if text_available:
        predictions_df["text"] = texts

    predictions_out = (
        f"generalization_predictions_"
        f"{EXPERIMENT_NAME.replace(' ', '_').lower()}.csv"
    )

    predictions_df.to_csv(predictions_out, index=False)

    print(f"Saved predictions: {predictions_out}")

    results_df = pd.DataFrame({
        "experiment": [EXPERIMENT_NAME],
        "n": [n],
        "correct": [correct],
        "accuracy": [acc],
        "accuracy_ci_lower": [acc_lo],
        "accuracy_ci_upper": [acc_hi],
        "f1": [f1],
        "f1_ci_lower": [f1_lo],
        "f1_ci_upper": [f1_hi],
    })
    out_name = f"generalization_result_{EXPERIMENT_NAME.replace(' ', '_').lower()}.csv"
    results_df.to_csv(out_name, index=False)
    print(f"\nSaved: {out_name}")