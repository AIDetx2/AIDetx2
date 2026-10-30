import pandas as pd
import os
import json
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import joblib

FEATURES_DIR = "features_ai"
MODELS_DIR = "mlp_multiclass_grid"
os.makedirs(MODELS_DIR, exist_ok=True)

print(f"Models will be saved to: {MODELS_DIR}/")

train_df = pd.read_csv(os.path.join(FEATURES_DIR, "features_train_ai.csv"))
val_df = pd.read_csv(os.path.join(FEATURES_DIR, "features_val_ai.csv"))
test_df = pd.read_csv(os.path.join(FEATURES_DIR, "features_test_ai.csv"))

feature_columns = [c for c in train_df.columns if c not in ["label", "doc_id"]]

X_train = train_df[feature_columns]
y_train = train_df["label"]
groups_train = train_df["doc_id"]

X_val = val_df[feature_columns]
y_val = val_df["label"]

X_test = test_df[feature_columns]
y_test = test_df["label"]

with open(os.path.join(MODELS_DIR, "feature_order.json"), "w") as f:
    json.dump(feature_columns, f, indent=4)

print(f"Train samples : {len(X_train)}")
print(f"Val samples   : {len(X_val)}")
print(f"Test samples  : {len(X_test)}")

print("\nTrain distribution:")
print(y_train.value_counts())
print("\nValidation distribution:")
print(y_val.value_counts())
print("\nTest distribution:")
print(y_test.value_counts())

le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train)
y_val_encoded = le.transform(y_val)
y_test_encoded = le.transform(y_test)

joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.joblib"))

label_map = {
    int(encoded): str(original)
    for encoded, original in zip(le.transform(le.classes_), le.classes_)
}
with open(os.path.join(MODELS_DIR, "label_map.json"), "w") as f:
    json.dump(label_map, f, indent=4)

print("\nLabel encoding:")
print(label_map)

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
    "f1_macro": "f1_macro",
    "accuracy": "accuracy",
    "roc_auc_ovr": "roc_auc_ovr",
    "roc_auc_ovr_weighted": "roc_auc_ovr_weighted",
}

cv_splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv_splitter,
    scoring=scoring,
    refit="f1_macro",
    verbose=2,
    n_jobs=4,
)

grid.fit(X_train, y_train_encoded, groups=groups_train)

print("\nBest Parameters:", grid.best_params_)
print("Best CV F1 macro:", grid.best_score_)

best_model = grid.best_estimator_
y_val_pred = best_model.predict(X_val)
print("\nValidation Results:")
print(classification_report(y_val_encoded, y_val_pred, target_names=le.classes_))

y_test_pred = best_model.predict(X_test)
print("\nTest Results:")
print(classification_report(y_test_encoded, y_test_pred, target_names=le.classes_))


path = os.path.join(MODELS_DIR, "best_mlp_multiclass.joblib")
joblib.dump(best_model, path)
print(f"Saved best multiclass MLP model to {path}")