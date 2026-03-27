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
        "Creativity often emerges in unexpected moments, shaped by curiosity and persistence. When people explore new ideas without fear of failure, they open the door to innovation and growth. Small experiments, even those that seem insignificant, can lead to meaningful discoveries over time. Consistency plays a crucial role, as progress is rarely the result of a single effort but rather a series of intentional steps. Learning from mistakes strengthens understanding and builds resilience. In a world that changes rapidly, adaptability becomes essential. By staying open-minded and engaged, individuals can continue to evolve, finding new ways to solve problems and express themselves effectively.",
        #Human
        "I have nothing to suggest which could effectively settle the solution of this problem. The idea that man should receive intimation of his connection with the surrounding world by a direct feeling which aims from the outset at serving this purpose sounds so strange and is so incongruous with the structure of our psychology that one is justified in attempting a psycho-analytic, that is, genetic explanation of such a feeling. Whereupon the following lines of thought present themselves. Normally there is nothing we are more certain of than the feeling of our self, our own ego. It seems to us an independent unitary thing, sharply outlined against everything else. That this is a deceptive appearance, and that on the contrary the ego extends inwards without any sharp delimitation, into an unconscious mental entity which we call the id and to which it forms a façade, was first discovered by psycho-analytic research, and the latter still has much to tell us about the relations of the ego to the id. But towards the outer world at any rate the ego seems to keep itself clearly and sharply outlined and delimited. There is only one state of mind in which it fails to do this—an unusual state, it is true, but not one that can be judged as pathological.",
    ]

    # ── Run predictions ───────────────────────────────────────────────────────
    print("Loading best model...")
    results = predict(
        sample_texts,
        model_path="best_model.joblib",
        reference_models_path="reference_models.joblib"
    )
    print_results(results)
    print("\n")
    print("GNB")
    results = predict(
        sample_texts,
        model_path="model_GNB.joblib",
        reference_models_path="reference_models.joblib"
    )
    print_results(results)
    print("\n")
    print("KNN")
    results = predict(
        sample_texts,
        model_path="model_KNN.joblib",
        reference_models_path="reference_models.joblib"
    )
    print_results(results)
    print("\n")
    print("SVM")
    results = predict(
        sample_texts,
        model_path="model_SVM.joblib",
        reference_models_path="reference_models.joblib"
    )
    print_results(results)
    print("\n")
    print("MLP")
    results = predict(
        sample_texts,
        model_path="model_MLP.joblib",
        reference_models_path="reference_models.joblib"
    )
    print_results(results)
    print("\n")
    print("XGB")
    results = predict(
        sample_texts,
        model_path="model_XGB.joblib",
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