import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
import textwrap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import get_scorer
from sklearn.utils import check_random_state
from sklearn.model_selection import train_test_split, GroupShuffleSplit

FEATURES_CSV = "features_binary_final.csv"

LABEL_COL = "label"

DATA_MODE = "single" # "single" for binary / "presplit" for multiclass

#For binary task (single)
GROUP_COL = "doc_id"
TEST_SIZE = 0.2
SPLIT_RANDOM_STATE = 42

#Files for multiclass
TEST_CSV = "features_ai/features_test_ai.csv"


#LABEL_ENCODER_PATH = ("../../AI_model/ai_model_hyperparam_tuning_final/label_encoder.joblib")
LABEL_ENCODER_PATH = None # None for binary / put path for multiclass

#MODEL_PATH = ("../../AI_model/ai_model_hyperparam_tuning_final/model_MLP.joblib")
MODEL_PATH = ("../../Binary_model/binary_models_hyperparam_tuning_final/model_MLP.joblib")

# "f1" for binary / "f1_macro" for multiclass
SCORING = "f1"

N_REPEATS = 10
RANDOM_STATE = 42

OUTPUT_DIR = "group_fp_binary_plot"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def group_permutation_importance(
    pipeline,
    X,
    y,
    groups: dict,
    scoring="f1",
    n_repeats=10,
    random_state=42,
):
    scorer = get_scorer(scoring)
    rng = check_random_state(random_state)

    baseline_score = scorer(pipeline, X, y)

    print(f"\nBaseline {scoring}: {baseline_score:.4f}")
    print("\n── Grouped Permutation Importance ──")

    results = {}

    for group_name, cols in groups.items():

        cols = [c for c in cols if c in X.columns]

        if not cols:
            print(
                f"[SKIP] group '{group_name}' has no matching "
                "columns in X"
            )
            continue

        drop_scores = np.zeros(n_repeats)

        for i in range(n_repeats):

            X_shuffled = X.copy()
            perm = rng.permutation(len(X_shuffled))

            X_shuffled[cols] = (
                X_shuffled[cols]
                .iloc[perm]
                .reset_index(drop=True)
                .values
            )

            shuffled_score = scorer(
                pipeline,
                X_shuffled,
                y,
            )

            drop_scores[i] = baseline_score - shuffled_score

        results[group_name] = {
            "importances_mean": drop_scores.mean(),
            "importances_std": drop_scores.std(),
            "importances": drop_scores,
        }

        print(
            f"{group_name:<30} "
            f"mean drop: {drop_scores.mean():.4f} "
            f"(+/- {drop_scores.std():.4f})"
        )

    return results

def load_data():
    if DATA_MODE == "single":

        df = pd.read_csv(FEATURES_CSV)

        if GROUP_COL is not None:
            drop_cols = [LABEL_COL, GROUP_COL]

            X = df.drop(columns=drop_cols)
            y = df[LABEL_COL]
            groups = df[GROUP_COL]
            gss = GroupShuffleSplit(
                n_splits=1,
                test_size=0.30,
                random_state=SPLIT_RANDOM_STATE,
            )

            train_idx, temp_idx = next(
                gss.split(X, y, groups=groups)
            )

            X_temp = X.iloc[temp_idx]
            y_temp = y.iloc[temp_idx]
            groups_temp = groups.iloc[temp_idx]

            gss_temp = GroupShuffleSplit(
                n_splits=1,
                test_size=0.50,
                random_state=SPLIT_RANDOM_STATE,
            )

            _, test_idx = next(
                gss_temp.split(
                    X_temp,
                    y_temp,
                    groups=groups_temp,
                )
            )

            return (
                X_temp.iloc[test_idx],
                y_temp.iloc[test_idx],
            )

        else:

            X = df.drop(columns=[LABEL_COL])
            y = df[LABEL_COL]

            _, X_test, _, y_test = train_test_split(
                X,
                y,
                test_size=TEST_SIZE,
                stratify=y,
                random_state=SPLIT_RANDOM_STATE,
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

        raise ValueError(
            f"Unknown DATA_MODE: {DATA_MODE!r}. "
            "Use 'single' or 'presplit'."
        )

if __name__ == "__main__":
    X, y = load_data()

    print(
        f"Loaded held-out test set: "
        f"{len(X)} samples, {len(X.columns)} features"
    )

    if LABEL_ENCODER_PATH is not None:

        label_encoder = joblib.load(LABEL_ENCODER_PATH)

        y = pd.Series(
            label_encoder.transform(y),
            index=y.index,
            name=y.name,
        )

        print(
            f"Labels encoded using: "
            f"{LABEL_ENCODER_PATH}"
        )

        print(
            f"Classes: "
            f"{list(label_encoder.classes_)}"
        )

    feature_groups = {

        "compression_and_information_theory": [
            "compression_ratio_1",
            "perplexity_1",
            "ncd_human",
            "ncd_ai",
            "ncd_diff",
            "ncsd_human",
            "ncsd_ai",
            "ncsd_diff",
            "shannon_entropy",
            "entropy_ratio_1",
        ],

        "lexical_and_vocabulary": [
            "lexical_richness",
            "lexical_density",
            "hapax_ratio",
            "uncommon_word_ratio",
            "vocabulary_richness_per100",
            "repetition_rate",
            "bigram_repetition_rate",
            "burstiness",
        ],

        "structural_features": [
            "avg_sentence_length",
            "sentence_length_variance",
            "punctuation_density",
        ],

        "readability_features": [
            "flesch_reading_ease",
            "gunning_fog",
            "smog_index",
        ],
    }

    pipeline = joblib.load(MODEL_PATH)

    print(f"\nLoaded model: {MODEL_PATH}")

    group_scores = group_permutation_importance(
        pipeline,
        X,
        y,
        feature_groups,
        scoring=SCORING,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )

    csv_rows = []

    for group_name, values in group_scores.items():

        row = {
            "group": group_name,
            "mean_importance": values["importances_mean"],
            "std_importance": values["importances_std"],
        }

        for i, score in enumerate(values["importances"], start=1):
            row[f"repeat_{i}"] = score

        csv_rows.append(row)

    results_df = pd.DataFrame(csv_rows)

    results_df = results_df.sort_values(
        "mean_importance",
        ascending=False,
    )

    csv_path = os.path.join(
        OUTPUT_DIR,
        "group_permutation_importance.csv",
    )

    results_df.to_csv(
        csv_path,
        index=False,
    )

    print(f"\nSaved: {csv_path}")

    plot_df = results_df.sort_values(
        "mean_importance",
        ascending=True,
    )

    labels = [
        textwrap.fill(g.replace("_", " ").capitalize(), width=22)
        for g in plot_df["group"]
    ]

    fig_height = max(2.5, 0.7 * len(plot_df) + 1.0)
    fig, ax = plt.subplots(figsize=(6.5, fig_height))

    ax.barh(
        range(len(plot_df)),
        plot_df["mean_importance"],
        xerr=plot_df["std_importance"],
        color="#3b6ea5",
        ecolor="gray",
        capsize=3,
    )

    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(labels, fontsize=13)
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel(f"Mean {SCORING} drop when group is shuffled", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    plot_path = os.path.join(
        OUTPUT_DIR,
        "group_permutation_importance.png",
    )

    plt.savefig(plot_path + ".png", dpi=300, bbox_inches="tight")

    plt.close()

    print(f"Saved: {plot_path}")

    print("\n── Final Group Importance ──")
    print(
        results_df[
            [
                "group",
                "mean_importance",
                "std_importance",
            ]
        ].to_string(index=False)
    )