import csv
from metrics_utils import load_models, evaluate_all, print_table, load_test_set

MODELS_DIR = "../../Binary_model/binary_models_hyperparam_tuning_final"
CSV_PATH = "../../Binary_model/features_binary_final.csv"
LABEL_COL = "label"
GROUP_COL = "doc_id"
RANDOM_STATE = 42

RANK_BY = "AUPRC"       
THRESHOLD = 0.5             
SAVE_CSV = "metrics_comparison_final.csv" 

MODEL_NAMES = ["XGB", "MLP"]


if __name__ == "__main__":
    model_paths = {
        name: f"{MODELS_DIR}/model_{name}.joblib" for name in MODEL_NAMES
    }
    models = load_models(model_paths=model_paths)

    X_test, y_test = load_test_set(
        csv_path=CSV_PATH,
        label_col=LABEL_COL,
        group_col=GROUP_COL,
        random_state=RANDOM_STATE,
    )

    results, _ = evaluate_all(models, X_test, y_test, threshold=THRESHOLD)
    print_table(results, rank_by=RANK_BY)

    if SAVE_CSV:
        with open(SAVE_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Model", "AUROC", "AUPRC", "Precision", "Recall"])
            for name, m in results.items():
                writer.writerow([name, m["AUROC"], m["AUPRC"], m["Precision"], m["Recall"]])
        print(f"\nSaved metrics table to: {SAVE_CSV}")