import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split, GroupShuffleSplit

FEATURES_CSV = "features_binary_allfeatures_wpos.csv" 
LABEL_COL = "label"


DATA_MODE = "presplit"  # "single" for binary / "presplit" for multiclass

#For binary task (single)
GROUP_COL = "doc_id"    
TEST_SIZE = 0.2        
SPLIT_RANDOM_STATE = 42

#Files for multiclass
TEST_CSV = "all_features_wpos/features_test_ai_all_features_wpos.csv" 
LABEL_ENCODER_PATH = "../../AI_model/ai_model_featurepermutation_wpos/label_encoder.joblib"
#LABEL_ENCODER_PATH = None  # None for binary / put path for multiclass

#MODELS_DIR = "../../Binary_model/binary_models_hyperparam_tuning_final" 
#MODELS_DIR = "../../Binary_model/binary_models_featurepermutation_wpos"
MODELS_DIR = "../../AI_model/ai_model_featurepermutation_wpos"
#MODELS_DIR = "../../AI_model/ai_model_hyperparam_tuning_final"
MODEL_NAMES = ["MLP","XGB","KNN","GNB","SVM"] 
SCORING = "f1_macro" # "f1" for binary / "f1_macro" for multiclass                          
N_REPEATS = 10
RANDOM_STATE = 42
TOP_N_PLOT = 15                       
OUTPUT_DIR = "fp_all_features_multiclass" 

PERMUTATION_SAMPLE_SIZE_BY_MODEL = {
    "KNN": 1000,
    "MLP": 5000,
}
SAMPLE_RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    if DATA_MODE == "single":
        df = pd.read_csv(FEATURES_CSV)

        if GROUP_COL is not None:
            drop_cols = [LABEL_COL, GROUP_COL]
            X = df.drop(columns=drop_cols)
            y = df[LABEL_COL]
            groups = df[GROUP_COL]

            gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SPLIT_RANDOM_STATE)
            train_idx, temp_idx = next(gss.split(X, y, groups=groups))

            X_temp = X.iloc[temp_idx]
            y_temp = y.iloc[temp_idx]
            groups_temp = groups.iloc[temp_idx]

            gss_temp = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SPLIT_RANDOM_STATE)
            _, test_idx = next(gss_temp.split(X_temp, y_temp, groups=groups_temp))

            X_test = X_temp.iloc[test_idx]
            y_test = y_temp.iloc[test_idx]
            return X_test, y_test

        else:
            X = df.drop(columns=[LABEL_COL])
            y = df[LABEL_COL]
            _, X_test, _, y_test = train_test_split(
                X, y, test_size=TEST_SIZE, stratify=y, random_state=SPLIT_RANDOM_STATE
            )
            return X_test, y_test

    elif DATA_MODE == "presplit":
        df_test = pd.read_csv(TEST_CSV)
        drop_cols = [LABEL_COL]
        if GROUP_COL is not None and GROUP_COL in df_test.columns:
            drop_cols.append(GROUP_COL)
        X_test = df_test.drop(columns=drop_cols)
        y_test = df_test[LABEL_COL]
        return X_test, y_test

    else:
        raise ValueError(f"Unknown DATA_MODE: {DATA_MODE!r} (use 'single' or 'presplit')")

def plot_top_features(feature_names, scores, title, top_n=15, filename=None, stds=None):
    indices = np.argsort(scores)[-top_n:]
    labels = [feature_names[i].replace("_", " ") for i in indices]

    fig_height = max(3.5, 0.32 * len(indices) + 1.0)
    fig, ax = plt.subplots(figsize=(6.5, fig_height))

    ax.barh(
        range(len(indices)), scores[indices],
        xerr=None if stds is None else stds[indices],
        color="#3b6ea5", capsize=2, ecolor="gray",
    )
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels(labels, fontsize=13)
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel("Mean importance (score drop)", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    base = filename or os.path.join(OUTPUT_DIR, f"{title.replace(' ', '_')}.png")
    root, _ = os.path.splitext(base)
    plt.savefig(root + ".png", dpi=300, bbox_inches="tight")
    plt.savefig(root + ".pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved: {root}.png / .pdf")


def rank_table(all_scores: dict, feature_names, n=5, top=True):
    table = {}
    for name, scores in all_scores.items():
        order = np.argsort(scores)[::-1] if top else np.argsort(scores)
        ranked_features = [feature_names[i] for i in order[:n]]
        table[name] = ranked_features
    return pd.DataFrame(table, index=[f"Rank {i+1}" for i in range(n)])


if __name__ == "__main__":
    X, y = load_data()
    feature_names = list(X.columns)

    if LABEL_ENCODER_PATH is not None:
        label_encoder = joblib.load(LABEL_ENCODER_PATH)
        y = pd.Series(label_encoder.transform(y), index=y.index, name=y.name)
        print(f"Labels encoded using: {LABEL_ENCODER_PATH}")
        print(f"Classes: {list(label_encoder.classes_)}")



    print(f"Features: {len(feature_names)}  |  Samples (full test set): {len(X)}")

    all_scores = {}

    for name in MODEL_NAMES:
        path = os.path.join(MODELS_DIR, f"model_{name}.joblib")
        try:
            pipeline = joblib.load(path)
        except FileNotFoundError:
            print(f"[SKIP] {path} not found")
            continue
        sample_size = PERMUTATION_SAMPLE_SIZE_BY_MODEL.get(name)
        if sample_size is not None and len(X) > sample_size:
            X_model = X.sample(n=sample_size, random_state=SAMPLE_RANDOM_STATE)
            y_model = y.loc[X_model.index]
            print(f"\n{name}: subsampled to {len(X_model)} samples for permutation importance.")
        else:
            X_model, y_model = X, y

        print(f"Computing permutation importance for {name}...")
        result = permutation_importance(
            pipeline, X_model, y_model,
            n_repeats=N_REPEATS,
            random_state=RANDOM_STATE,
            scoring=SCORING,
            n_jobs=-1,
        )
        scores = result.importances_mean
        all_scores[name] = scores

        plot_top_features(
            feature_names, scores, f"{name} Permutation Importance",
            top_n=TOP_N_PLOT,
            filename=os.path.join(OUTPUT_DIR, f"perm_importance_{name}.png"),
        )

    if not all_scores:
        raise SystemExit("No models were loaded — check MODELS_DIR / MODEL_NAMES.")

    top5 = rank_table(all_scores, feature_names, n=5, top=True)
    bottom5 = rank_table(all_scores, feature_names, n=5, top=False)

    print("\n── Top 5 Most Important Features (per model) ──")
    print(top5.to_string())
    print("\n── Bottom 5 Least Important Features (per model) ──")
    print(bottom5.to_string())

    top5.to_csv(os.path.join(OUTPUT_DIR, "top5_features.csv"))
    bottom5.to_csv(os.path.join(OUTPUT_DIR, "bottom5_features.csv"))
    print(f"\nSaved: {OUTPUT_DIR}/top5_features.csv")
    print(f"Saved: {OUTPUT_DIR}/bottom5_features.csv")

    full_df = pd.DataFrame(all_scores, index=feature_names)
    full_df["mean_across_models"] = full_df.mean(axis=1)
    full_df = full_df.sort_values("mean_across_models", ascending=False)
    full_df.to_csv(os.path.join(OUTPUT_DIR, "full_importance_scores.csv"))
    print(f"Saved: {OUTPUT_DIR}/full_importance_scores.csv")