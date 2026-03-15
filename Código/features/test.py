import joblib
import json
import os
from feature_extractor import FeatureExtractor


def predict(texts, model_path="best_model.joblib", reference_models_path="reference_models.joblib"):
    """
    Predict whether texts are human or AI generated.
    
    Args:
        texts: str or list of str
        model_path: path to saved classifier pipeline
        reference_models_path: path to saved reference bytes
    
    Returns:
        List of dicts with prediction results
    """
    # Load model and reference models
    pipeline         = joblib.load(model_path)
    reference_models = joblib.load(reference_models_path)

    # Recreate extractor with reference models
    extractor = FeatureExtractor(reference_models=reference_models)

    if isinstance(texts, str):
        texts = [texts]

    results = []
    for i, text in enumerate(texts):
        print(f"  Processing text {i+1}/{len(texts)}...", flush=True)

        # Extract features
        features = extractor.extract(text)

        # Convert to DataFrame row (same format as training)
        import pandas as pd
        df_row = pd.DataFrame([features])

        # Predict
        pred = pipeline.predict(df_row)[0]
        label = "AI" if pred == 1 else "Human"

        # Confidence score if available
        confidence = None
        try:
            if hasattr(pipeline.named_steps["clf"], "predict_proba"):
                prob = pipeline.predict_proba(df_row)[0]
                confidence = f"{max(prob):.2%}"
            elif hasattr(pipeline.named_steps["clf"], "decision_function"):
                score = pipeline.decision_function(df_row)[0]
                import numpy as np
                confidence = f"{1 / (1 + np.exp(-abs(score))):.2%}"
        except Exception:
            pass

        results.append({
            "text_preview": text[:80] + "..." if len(text) > 80 else text,
            "prediction":   label,
            "confidence":   confidence,
        })

    return results


def print_results(results):
    print("\n══ PREDICTIONS ══════════════════════════════")
    for i, r in enumerate(results, 1):
        conf_str = f"  confidence: {r['confidence']}" if r['confidence'] else ""
        print(f"\n[{i}] {r['prediction']}{conf_str}")
        print(f"    \"{r['text_preview']}\"")
    print()


if __name__ == "__main__":

    # ── Sample texts to test ──────────────────────────────────────────────────
    sample_texts = [
        # Likely AI
        "Morning light slipped through cracked blinds, painting the room in gold. Elena stretched, feeling the crisp air of a new day buzzing against her skin "

        #Human-like
        "Hi my name is Diogo, I am a student at University of Aveiro and i am 22 years old."
    ]

    # ── Run predictions ───────────────────────────────────────────────────────
    print("Loading models...")
    results = predict(
        sample_texts,
        model_path="best_model.joblib",
        reference_models_path="reference_models.joblib"
    )
    print_results(results)

    # ── Optional: test from a JSONL file ─────────────────────────────────────
    # Uncomment to test on texts from a file
    #
    # TEST_FILE = "test_samples.jsonl"
    # if os.path.exists(TEST_FILE):
    #     texts_from_file = []
    #     with open(TEST_FILE, "r", encoding="utf-8") as f:
    #         for line in f:
    #             obj = json.loads(line.strip())
    #             texts_from_file.append(obj["text"])
    #     results = predict(texts_from_file)
    #     print_results(results)