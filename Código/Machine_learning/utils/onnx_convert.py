import json
import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

FEATURES_DIR = "features_ai"
MODELS_DIR = "ai_model_hyperparam_tuning_final"
NAME = "MLP"

model = joblib.load(f"{MODELS_DIR}/model_{NAME}.joblib")
n_features = model.n_features_in_
clf_step = model.named_steps["clf"]
print("Features:", n_features, "| Classes:", clf_step.classes_)

onnx_model = convert_sklearn(
    model,
    initial_types=[("float_input", FloatTensorType([None, n_features]))],
    options={id(clf_step): {"zipmap": False}},
    target_opset={"": 17, "ai.onnx.ml": 3},
)
onnx_path = f"{MODELS_DIR}/ai_model_{NAME}.onnx"
with open(onnx_path, "wb") as f:
    f.write(onnx_model.SerializeToString())
print("Saved:", onnx_path)

feature_order = json.load(open(f"{MODELS_DIR}/feature_order.json"))
test_df = pd.read_csv(f"{FEATURES_DIR}/features_test_ai.csv")
X_test = test_df[feature_order]  

sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
print("ONNX outputs:", [o.name for o in sess.get_outputs()])

def compare(X_df, tag):
    onnx_labels, onnx_probs = sess.run(None, {"float_input": X_df.to_numpy(dtype=np.float32)})
    sk_probs = model.predict_proba(X_df)
    sk_labels = model.predict(X_df)
    print(f"[{tag}] probs shape: {onnx_probs.shape}"
          f" | max |prob diff|: {np.abs(onnx_probs - sk_probs).max():.2e}"
          f" | label mismatches: {(onnx_labels != sk_labels).sum()}/{len(sk_labels)}")

compare(X_test, "test set")

X_nan = X_test.iloc[:200].copy()
mask = np.random.default_rng(0).random(X_nan.shape) < 0.05
compare(X_nan.mask(mask), "with NaNs")

label_map = json.load(open(f"{MODELS_DIR}/label_map.json"))
onnx_labels, onnx_probs = sess.run(None, {"float_input": X_test.iloc[:5].to_numpy(dtype=np.float32)})
for lab, p in zip(onnx_labels, onnx_probs):
    print(label_map[str(int(lab))], np.round(p, 3))