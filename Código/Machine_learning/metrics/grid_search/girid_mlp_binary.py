import pandas as pd
import os
import json
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.neural_network import MLPClassifier
import joblib

MODELS_DIR = "binary_models_mlp"
os.makedirs(MODELS_DIR, exist_ok=True)

df = pd.read_csv("features_binary_final.csv")

groups = df["doc_id"]

non_feature_cols = ["label", "doc_id"]
non_numeric_cols = (
    df.drop(columns=non_feature_cols)
    .select_dtypes(exclude="number")
    .columns.tolist()
)
if non_numeric_cols:
    print("Dropping additional non-numeric columns from features:", non_numeric_cols)

X = df.drop(columns=non_feature_cols + non_numeric_cols)
y = df["label"]

feature_order = X.columns.tolist()
with open(os.path.join(MODELS_DIR, "feature_order.json"), "w") as f:
    json.dump(feature_order, f, indent=4)

print("Feature order saved:")
print(feature_order)
print(f"Total samples : {len(df)}")
print(f"Distribution:\n{y.value_counts()}\n")

gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_idx, temp_idx = next(gss.split(X, y, groups=groups))

X_train = X.iloc[train_idx]
y_train = y.iloc[train_idx]
groups_train = groups.iloc[train_idx]

X_temp = X.iloc[temp_idx]
y_temp = y.iloc[temp_idx]
groups_temp = groups.iloc[temp_idx]

gss_temp = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
val_idx, test_idx = next(gss_temp.split(X_temp, y_temp, groups=groups_temp))

X_val = X_temp.iloc[val_idx]
y_val = y_temp.iloc[val_idx]

X_test = X_temp.iloc[test_idx]
y_test = y_temp.iloc[test_idx]

train_docs = set(groups_train)
val_docs = set(groups_temp.iloc[val_idx])
test_docs = set(groups_temp.iloc[test_idx])

print("\nDocument overlap:")
print(f"Train ∩ Val  : {len(train_docs & val_docs)}")
print(f"Train ∩ Test : {len(train_docs & test_docs)}")
print(f"Val   ∩ Test : {len(val_docs & test_docs)}")

assert len(train_docs & val_docs) == 0
assert len(train_docs & test_docs) == 0
assert len(val_docs & test_docs) == 0

print(f"Train : {len(X_train)} samples ({len(X_train)/len(df):.0%})")
print(f"Val   : {len(X_val)} samples ({len(X_val)/len(df):.0%})")
print(f"Test  : {len(X_test)} samples ({len(X_test)/len(df):.0%})\n")

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
    ("clf", MLPClassifier(max_iter=300, random_state=42, early_stopping=True)),
])

param_grid = {
    "clf__hidden_layer_sizes": [(64,), (128,), (128, 64)],  
    "clf__activation": ["relu", "tanh"],                     
    "clf__alpha": [0.0001, 0.001],                           
    "clf__learning_rate_init": [0.001, 0.01],                 
    "clf__batch_size": [128, 256],                            
    "clf__learning_rate": ["constant", "adaptive"],
}

scoring = {
    "f1": "f1",
    "accuracy": "accuracy",
    "roc_auc": "roc_auc",              
    "average_precision": "average_precision", 
}

cv_splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv_splitter,
    scoring=scoring,
    refit="f1",
    verbose=2,
    n_jobs=4,
)

grid.fit(X_train, y_train, groups=groups_train)

print("\nBest Parameters:", grid.best_params_)
print("Best CV F1:", grid.best_score_)

best_model = grid.best_estimator_
y_val_pred = best_model.predict(X_val)
print("\nValidation Results:")
print(classification_report(y_val, y_val_pred, target_names=["Human", "AI"]))

y_test_pred = best_model.predict(X_test)
print("\nTest Results:")
print(classification_report(y_test, y_test_pred, target_names=["Human", "AI"]))

path = os.path.join(MODELS_DIR, "best_mlp.joblib")
joblib.dump(best_model, path)
print(f"Saved best MLP model to {path}")