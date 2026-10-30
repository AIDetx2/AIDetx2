import os
import time
import json
import joblib
import numpy as np
import pandas as pd
import psutil
import threading
import torch
import sys
from pathlib import Path
from torch import nn
from transformers import BertTokenizer, BertModel
import warnings

BERT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BERT_DIR))

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))

print(f"SLURM CPUs: {os.environ.get('SLURM_CPUS_PER_TASK')}")
print(f"PyTorch threads: {torch.get_num_threads()}")

N_LATENCY_SAMPLES = 100
N_THROUGHPUT_SAMPLES = 500
RANDOM_STATE = 42
OUTPUT_DIR = "resource_comparison_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FORCE_CPU_FOR_DL = True

RAM_SAMPLE_INTERVAL_SEC = 0.001


class PeakRSSMonitor:
    def __init__(self, interval_sec=RAM_SAMPLE_INTERVAL_SEC):
        self.interval_sec = interval_sec
        self.process = psutil.Process(os.getpid())
        self.peak_rss = self.process.memory_info().rss
        self._stop_event = threading.Event()
        self._thread = None

    def _monitor(self):
        while not self._stop_event.is_set():
            rss = self.process.memory_info().rss
            if rss > self.peak_rss:
                self.peak_rss = rss
            self._stop_event.wait(self.interval_sec)

    def start(self):
        self.peak_rss = self.process.memory_info().rss
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._monitor, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
        rss = self.process.memory_info().rss
        if rss > self.peak_rss:
            self.peak_rss = rss
        return self.peak_rss


ML_MODELS = {
    "MLP (tuned)": "binary_models_hyperparam_tuning_final/model_MLP.joblib",
}

ML_TEST_CSV = "features_binary_final.csv"
ML_LABEL_COL = "label"
ML_DROP_COLS = ["label", "doc_id"]

DL_MODELS = {
    "BERT (binary, head+tail)": "../bert_models_headtail/saved_model_binary_final",
}
DL_TEXT_SOURCE = "../bert_models_headtail/features_binary_final_with_text.csv"
DL_TEXT_COL = "text"

TRAINING_TIME_MINUTES = {
    "MLP (tuned)": None,
    "BERT (binary, head+tail)": None,
}

def ml_model_size_bytes(path):
    return os.path.getsize(path)


def ml_param_count(pipeline):
    clf = pipeline.named_steps["clf"]
    cls_name = type(clf).__name__

    if cls_name == "GaussianNB":
        return int(clf.theta_.size + clf.var_.size + clf.class_prior_.size)
    elif cls_name == "LinearSVC":
        return int(clf.coef_.size + clf.intercept_.size)
    elif cls_name == "KNeighborsClassifier":
        n_samples = getattr(clf, "n_samples_fit_", None)
        n_features = getattr(clf, "n_features_in_", None)
        return int(n_samples * n_features) if n_samples and n_features else None
    elif cls_name == "XGBClassifier":
        try:
            return int(len(clf.get_booster().trees_to_dataframe()))
        except Exception:
            return None
    elif cls_name == "MLPClassifier":
        return int(sum(c.size for c in clf.coefs_) + sum(i.size for i in clf.intercepts_))
    else:
        return None



def benchmark_ml_inference(pipeline, X):
    X_latency = X.iloc[:N_LATENCY_SAMPLES] if len(X) >= N_LATENCY_SAMPLES else X
    X_throughput = X.iloc[:N_THROUGHPUT_SAMPLES] if len(X) >= N_THROUGHPUT_SAMPLES else X

    ram_monitor = PeakRSSMonitor()
    ram_monitor.start()

    _ = pipeline.predict(X_latency.iloc[:5])

    per_sample_times = []

    for i in range(len(X_latency)):
        row = X_latency.iloc[[i]]

        start = time.perf_counter()
        _ = pipeline.predict(row)
        per_sample_times.append(time.perf_counter() - start)

    ms_per_sample = float(np.mean(per_sample_times)) * 1000

    for i in range(min(5, len(X_throughput))):
        _ = pipeline.predict(X_throughput.iloc[[i]])

    start = time.perf_counter()

    for i in range(len(X_throughput)):
        _ = pipeline.predict(X_throughput.iloc[[i]])

    elapsed = time.perf_counter() - start

    samples_per_sec = (
        len(X_throughput) / elapsed if elapsed > 0 else None
    )

    peak_rss_bytes = ram_monitor.stop()
    peak_mem_mb = peak_rss_bytes / (1024 ** 2)

    return {
        "ms_per_sample": ms_per_sample,
        "samples_per_sec": samples_per_sec,
        "peak_mem_mb": peak_mem_mb,
        "n_latency_samples": len(X_latency),
        "n_throughput_samples": len(X_throughput),
    }

def evaluate_ml_models():
    df_test = pd.read_csv(ML_TEST_CSV)
    X = df_test.drop(columns=[c for c in ML_DROP_COLS if c in df_test.columns])

    results = []
    for name, path in ML_MODELS.items():
        if not os.path.exists(path):
            print(f"[SKIP] {name}: {path} not found")
            continue

        print(f"\n-- {name} --")
        pipeline = joblib.load(path)

        size_bytes = ml_model_size_bytes(path)
        n_params = ml_param_count(pipeline)
        bench = benchmark_ml_inference(pipeline, X)

        print(f"  Size: {size_bytes/1024:.1f} KB")
        print(f"  Params/effective size: {n_params}")
        print(f"  Latency: {bench['ms_per_sample']:.3f} ms/sample")
        print(f"  Throughput: {bench['samples_per_sec']:.1f} samples/sec")
        print(f"  Peak RSS: {bench['peak_mem_mb']:.2f} MB")

        results.append({
            "model": name, "type": "ML",
            "size_kb": size_bytes / 1024,
            "n_params": n_params,
            "ms_per_sample": bench["ms_per_sample"],
            "samples_per_sec": bench["samples_per_sec"],
            "peak_mem_mb": bench["peak_mem_mb"],
            "training_time_min": TRAINING_TIME_MINUTES.get(name),
        })

    return results

def dl_model_size_bytes(saved_dir):
    total = 0
    for root, _, files in os.walk(saved_dir):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total

def dl_weights_only_size_bytes(saved_dir):
    weights_path = os.path.join(saved_dir, "weights.pt")
    return os.path.getsize(weights_path) if os.path.exists(weights_path) else None

def dl_param_count(model):
    return int(sum(p.numel() for p in model.parameters()))

def load_dl_texts(n):
    if not os.path.exists(DL_TEXT_SOURCE):
        print(f"[WARNING] {DL_TEXT_SOURCE} not found -- DL inference benchmark skipped.")
        return None
    df = pd.read_csv(DL_TEXT_SOURCE)
    if DL_TEXT_COL not in df.columns:
        print(f"[WARNING] '{DL_TEXT_COL}' column not in {DL_TEXT_SOURCE} -- DL inference benchmark skipped.")
        return None
    return df[DL_TEXT_COL].dropna().astype(str).tolist()[:n]


def benchmark_dl_inference(saved_dir, texts):

    class BinaryClassifier(nn.Module):
        def __init__(self, model_name, dropout=0.3):
            super().__init__()
            self.bert = BertModel.from_pretrained(model_name)
            self.dropout = nn.Dropout(dropout)
            self.fc1 = nn.Linear(768, 256)
            self.relu = nn.ReLU()
            self.dropout2 = nn.Dropout(0.1)
            self.fc2 = nn.Linear(256, 1)

        def forward(self, input_ids, attention_mask):
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            cls = outputs.last_hidden_state[:, 0, :]
            x = self.dropout(cls)
            x = self.fc1(x)
            x = self.relu(x)
            x = self.dropout2(x)
            return self.fc2(x).squeeze(-1)

    class TemperatureScaler(nn.Module):
        def __init__(self):
            super().__init__()
            self.temperature = nn.Parameter(torch.ones(1))

        def forward(self, logits):
            return logits / self.temperature.clamp(min=1e-3)

    def _tokenize_head_tail(text, tokenizer, max_length, head_tokens):
        tail_tokens = max_length - 3 - head_tokens
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Token indices sequence length is longer than the specified maximum",
            )
            token_ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)

        if len(token_ids) <= head_tokens + tail_tokens:
            return tokenizer(
                text, return_tensors="pt",
                truncation=True, max_length=max_length, padding=True,
            )

        head = token_ids[:head_tokens]
        tail = token_ids[-tail_tokens:]
        cls_id = tokenizer.cls_token_id
        sep_id = tokenizer.sep_token_id
        pad_id = tokenizer.pad_token_id
        ids = [cls_id] + head + [sep_id] + tail + [sep_id]
        pad_len = max_length - len(ids)
        ids = ids + [pad_id] * pad_len
        mask = [1] * (max_length - pad_len) + [0] * pad_len
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.tensor([mask], dtype=torch.long),
        }

    def load_model_local(saved_dir, device):
        with open(os.path.join(saved_dir, "meta.json")) as f:
            meta = json.load(f)
        tokenizer = BertTokenizer.from_pretrained(saved_dir)
        model = BinaryClassifier(meta["model_name"], meta["dropout"])
        model.load_state_dict(torch.load(os.path.join(saved_dir, "weights.pt"), map_location=device))
        model.eval().to(device)
        temp_scaler = TemperatureScaler()
        temp_scaler.temperature = nn.Parameter(torch.tensor([meta["temp_weight"]]))
        temp_scaler = temp_scaler.to(device)
        return model, tokenizer, temp_scaler, meta

    def predict_local(model, tokenizer, temp_scaler, meta, text, device):
        model.eval()
        enc = _tokenize_head_tail(text, tokenizer, meta["max_length"], meta["head_tokens"])
        with torch.no_grad():
            logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            logits = temp_scaler(logits)
            prob = torch.sigmoid(logits).item()
        return {"label": int(prob > meta["threshold"]), "probability": round(prob, 4)}

    device = torch.device("cpu") if FORCE_CPU_FOR_DL else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model, tokenizer, temp_scaler, meta = load_model_local(saved_dir, device)
    n_params = dl_param_count(model)

    texts_latency = texts[:N_LATENCY_SAMPLES]
    texts_throughput = (texts * (N_THROUGHPUT_SAMPLES // len(texts) + 1))[:N_THROUGHPUT_SAMPLES]

    ram_monitor = PeakRSSMonitor()
    ram_monitor.start()

    for t in texts_latency[:5]:
        _ = predict_local(model, tokenizer, temp_scaler, meta, t, device)

    per_sample_times = []
    for t in texts_latency:
        start = time.perf_counter()
        _ = predict_local(model, tokenizer, temp_scaler, meta, t, device)
        per_sample_times.append(time.perf_counter() - start)
    ms_per_sample = float(np.mean(per_sample_times)) * 1000

    for t in texts_throughput[:5]:
        _ = predict_local(
            model, tokenizer, temp_scaler, meta, t, device
        )

    start = time.perf_counter()

    for t in texts_throughput:
        _ = predict_local(
            model, tokenizer, temp_scaler, meta, t, device
        )

    elapsed = time.perf_counter() - start

    samples_per_sec = (
        len(texts_throughput) / elapsed if elapsed > 0 else None
    )


    peak_rss_bytes = ram_monitor.stop()
    peak_mem_mb = peak_rss_bytes / (1024 ** 2)

    return {
        "ms_per_sample": ms_per_sample,
        "samples_per_sec": samples_per_sec,
        "peak_mem_mb": peak_mem_mb,
        "n_params": n_params,
        "n_latency_samples": len(texts_latency),
        "n_throughput_samples": len(texts_throughput),
    }

def evaluate_dl_models():
    results = []
    if not DL_MODELS:
        return results

    texts = load_dl_texts(max(N_LATENCY_SAMPLES, N_THROUGHPUT_SAMPLES))
    if texts is None:
        return results

    for name, saved_dir in DL_MODELS.items():
        if not os.path.exists(saved_dir):
            print(f"[SKIP] {name}: {saved_dir} not found")
            continue

        print(f"\n-- {name} --")
        full_size = dl_model_size_bytes(saved_dir)
        weights_size = dl_weights_only_size_bytes(saved_dir)
        bench = benchmark_dl_inference(saved_dir, texts)

        print(f"  Size (full saved_model dir): {full_size/1024/1024:.2f} MB")
        print(f"  Size (weights.pt only): {weights_size/1024/1024:.2f} MB" if weights_size else "  Size (weights.pt only): n/a")
        print(f"  Params: {bench['n_params']:,}")
        print(f"  Latency: {bench['ms_per_sample']:.3f} ms/sample")
        print(f"  Throughput: {bench['samples_per_sec']:.2f} samples/sec")
        print(f"  Peak RSS: {bench['peak_mem_mb']:.2f} MB")

        results.append({
            "model": name, "type": "DL",
            "size_kb": full_size / 1024,
            "size_kb_weights_only": weights_size / 1024 if weights_size else None,
            "n_params": bench["n_params"],
            "ms_per_sample": bench["ms_per_sample"],
            "samples_per_sec": bench["samples_per_sec"],
            "peak_mem_mb": bench["peak_mem_mb"],
            "training_time_min": TRAINING_TIME_MINUTES.get(name),
        })

    return results


if __name__ == "__main__":
    print("== ML MODELS ==")
    ml_results = evaluate_ml_models()

    print("\n== DL MODELS ==")
    dl_results = evaluate_dl_models()

    all_results = ml_results + dl_results
    if not all_results:
        raise SystemExit("No models evaluated -- check ML_MODELS / DL_MODELS paths.")

    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(OUTPUT_DIR, "resource_comparison.csv"), index=False)

    print("\n== FINAL COMPARISON ==")
    cols = ["model", "type", "size_kb", "n_params", "ms_per_sample",
            "samples_per_sec", "peak_mem_mb", "training_time_min"]
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))

    if df["training_time_min"].isna().any():
        print("\nNOTE: some training_time_min values are missing -- fill in "
              "TRAINING_TIME_MINUTES from your actual training logs before "
              "using this table in your dissertation.")

    print(f"\nSaved: {OUTPUT_DIR}/resource_comparison.csv")