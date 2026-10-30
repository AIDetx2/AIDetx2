import os
import sys
import json
import warnings
from pathlib import Path

import torch
import pandas as pd
import numpy as np

from torch import nn
from transformers import BertTokenizer, BertModel

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from temperature_scaller import TemperatureScaler

HUMAN_DIR = "metrics/unseen_test/human_text"
AI_DIR = "metrics/unseen_test/AI_text"

MODEL_DIR = "bert_models_headtail/saved_model_binary_final"

OUTPUT_CSV = "metrics/unseen_test/bert_domain_shift_predictions.csv"

BATCH_SIZE = 32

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

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        cls = outputs.last_hidden_state[:, 0, :]

        x = self.dropout(cls)

        x = self.fc1(x)

        x = self.relu(x)

        x = self.dropout2(x)

        return self.fc2(x).squeeze(-1)

def load_model(saved_dir, device):

    print(f"\nLoading BERT model from: {saved_dir}")

    meta_path = os.path.join(saved_dir, "meta.json")

    if not os.path.exists(meta_path):
        raise SystemExit(
            f"Missing meta.json in {saved_dir}"
        )

    with open(meta_path, "r") as f:
        meta = json.load(f)

    print(f"  Model:            {meta['model_name']}")
    print(f"  Max length:       {meta['max_length']}")
    print(f"  Head tokens:      {meta['head_tokens']}")
    print(f"  Tail tokens:      {meta['tail_tokens']}")
    print(f"  Threshold:        {meta['threshold']}")
    print(f"  Temperature:      {meta['temp_weight']}")

    tokenizer = BertTokenizer.from_pretrained(saved_dir)

    model = BinaryClassifier(
        meta["model_name"],
        meta["dropout"]
    )

    weights_path = os.path.join(
        saved_dir,
        "weights.pt"
    )

    if not os.path.exists(weights_path):
        raise SystemExit(
            f"Missing weights.pt in {saved_dir}"
        )

    model.load_state_dict(
        torch.load(
            weights_path,
            map_location=device
        )
    )

    model.eval()
    model.to(device)

    temp_scaler = TemperatureScaler()

    temp_scaler.temperature = nn.Parameter(
        torch.tensor(
            [meta["temp_weight"]],
            dtype=torch.float32
        )
    )

    temp_scaler = temp_scaler.to(device)

    return model, tokenizer, temp_scaler, meta

def tokenize_head_tail(
    text,
    tokenizer,
    max_length,
    head_tokens
):
    tail_tokens = max_length - 3 - head_tokens

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        token_ids = tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False
        )

    total_real = head_tokens + tail_tokens

    if len(token_ids) <= total_real:

        encoding = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding="max_length"
        )

        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"]
        }

    head = token_ids[:head_tokens]

    tail = token_ids[-tail_tokens:]

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id

    ids = (
        [cls_id]
        + head
        + [sep_id]
        + tail
        + [sep_id]
    )

    pad_len = max_length - len(ids)

    ids = ids + [pad_id] * pad_len

    mask = (
        [1] * (max_length - pad_len)
        + [0] * pad_len
    )

    return {
        "input_ids": torch.tensor(
            [ids],
            dtype=torch.long
        ),

        "attention_mask": torch.tensor(
            [mask],
            dtype=torch.long
        )
    }

def load_txt_folder(folder, label):

    records = []

    if not os.path.isdir(folder):

        print(
            f"[WARNING] {folder} not found — skipping."
        )

        return records

    for root, _, files in os.walk(folder):

        for fname in sorted(files):

            if not fname.lower().endswith(".txt"):
                continue

            path = os.path.join(root, fname)

            with open(
                path,
                "r",
                encoding="utf-8",
                errors="ignore"
            ) as f:

                text = f.read().strip()

            if not text:

                print(
                    f"[SKIP] {path}: empty file"
                )

                continue

            relative_path = os.path.relpath(
                path,
                folder
            )

            doc_id = os.path.splitext(
                relative_path
            )[0].replace(
                os.sep,
                "_"
            )

            records.append({
                "text": text,
                "label": label,
                "doc_id": doc_id
            })

    return records

def predict_batch(
    texts,
    model,
    tokenizer,
    temp_scaler,
    meta,
    device
):

    input_ids = []
    attention_masks = []

    for text in texts:

        enc = tokenize_head_tail(
            text,
            tokenizer,
            meta["max_length"],
            meta["head_tokens"]
        )

        input_ids.append(
            enc["input_ids"].squeeze(0)
        )

        attention_masks.append(
            enc["attention_mask"].squeeze(0)
        )

    input_ids = torch.stack(input_ids).to(device)

    attention_masks = torch.stack(
        attention_masks
    ).to(device)

    with torch.no_grad():

        logits = model(
            input_ids,
            attention_masks
        )

        logits = temp_scaler(logits)

        probabilities = torch.sigmoid(
            logits
        ).cpu().numpy()

    threshold = meta["threshold"]

    predictions = (
        probabilities > threshold
    ).astype(int)

    return predictions, probabilities

if __name__ == "__main__":

    print("=" * 70)
    print("BERT UNSEEN / DOMAIN-SHIFT EVALUATION")
    print("=" * 70)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"\nDevice: {device}")

    if device.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print("\nLoading unseen data...")

    human_records = load_txt_folder(
        HUMAN_DIR,
        label=0
    )

    ai_records = load_txt_folder(
        AI_DIR,
        label=1
    )

    records = human_records + ai_records

    if not records:

        raise SystemExit(
            "No .txt files found."
        )

    df = pd.DataFrame(records)

    print(
        f"Human documents: {len(human_records)}"
    )

    print(
        f"AI documents:    {len(ai_records)}"
    )

    print(
        f"Total documents: {len(df)}"
    )

    model, tokenizer, temp_scaler, meta = load_model(
        MODEL_DIR,
        device
    )

    print(
        f"\nRunning inference with batch size "
        f"{BATCH_SIZE}..."
    )

    texts = df["text"].tolist()

    all_predictions = []
    all_probabilities = []

    for start in range(
        0,
        len(texts),
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(texts)
        )

        batch_texts = texts[start:end]

        predictions, probabilities = predict_batch(
            batch_texts,
            model,
            tokenizer,
            temp_scaler,
            meta,
            device
        )

        all_predictions.extend(
            predictions
        )

        all_probabilities.extend(
            probabilities
        )

        print(
            f"  Processed {end}/{len(texts)}"
        )

    y_true = df["label"].to_numpy()

    y_pred = np.array(
        all_predictions
    )

    y_prob = np.array(
        all_probabilities
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    print("\n" + "=" * 70)
    print("UNSEEN TEST RESULTS")
    print("=" * 70)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")

    print("\nConfusion matrix:")
    print(cm)

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Human", "AI"],
            digits=4
        )
    )

    output_df = pd.DataFrame({
        "doc_id": df["doc_id"],
        "true_label": y_true,
        "predicted_label": y_pred,
        "predicted_probability": y_prob,
    })

    output_df["true_class"] = output_df[
        "true_label"
    ].map({
        0: "Human",
        1: "AI"
    })

    output_df["predicted_class"] = output_df[
        "predicted_label"
    ].map({
        0: "Human",
        1: "AI"
    })

    os.makedirs(
        os.path.dirname(OUTPUT_CSV),
        exist_ok=True
    )

    output_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print(
        f"\nPredictions saved -> {OUTPUT_CSV}"
    )

    print(
        "\nRaw text was NOT saved to the CSV."
    )

    print("\nDone.")