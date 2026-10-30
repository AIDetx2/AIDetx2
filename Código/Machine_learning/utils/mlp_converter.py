import json
import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort
from sklearn.model_selection import GroupShuffleSplit
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

MODELS_DIR = "../../AI_model/ai_model"
NAME = "MLP"

model = joblib.load(f"{MODELS_DIR}/model_{NAME}.joblib")
n_features = model.n_features_in_
clf_step = model.named_steps["clf"]
print("Features:", n_features)

onnx_model = convert_sklearn(
    model,
    initial_types=[("float_input", FloatTensorType([None, n_features]))],
    options={id(clf_step): {"zipmap": False}},
    target_opset={"": 17, "ai.onnx.ml": 3},
)
onnx_path = f"{MODELS_DIR}/binary_model_{NAME}.onnx"
with open(onnx_path, "wb") as f:
    f.write(onnx_model.SerializeToString())
print("Saved:", onnx_path)

df = pd.read_csv("features_binary_allfeatures_wpos.csv")
groups = df["doc_id"]
X = df.drop(columns=["label", "doc_id"])
y = df["label"]

feature_order = json.load(open(f"{MODELS_DIR}/feature_order.json"))
assert list(X.columns) == feature_order, "Column order mismatch!"

train_idx, temp_idx = next(
    GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42).split(X, y, groups=groups)
)
X_temp, y_temp, groups_temp = X.iloc[temp_idx], y.iloc[temp_idx], groups.iloc[temp_idx]
val_idx, test_idx = next(
    GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42).split(X_temp, y_temp, groups=groups_temp)
)
X_test = X_temp.iloc[test_idx]

sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
print("ONNX outputs:", [o.name for o in sess.get_outputs()])

def compare(X_df, tag):
    onnx_labels, onnx_probs = sess.run(None, {"float_input": X_df.to_numpy(dtype=np.float32)})
    sk_probs = model.predict_proba(X_df)
    sk_labels = model.predict(X_df)
    print(f"[{tag}] max |prob diff|: {np.abs(onnx_probs - sk_probs).max():.2e}"
          f" | label mismatches: {(onnx_labels != sk_labels).sum()}/{len(sk_labels)}")

compare(X_test, "test set")

X_nan = X_test.copy().iloc[:200]
rng = np.random.default_rng(0)
mask = rng.random(X_nan.shape) < 0.05
X_nan = X_nan.mask(mask)
compare(X_nan, "with NaNs")