import joblib
import json
import os
from Código.machine_learning.Features.feature_extractor_no_ncd import FeatureExtractor


def predict(texts, model_path="best_model.joblib", reference_models_path="reference_models_3.joblib"):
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
        if pred == 0:
            label = "deepseek"
        elif pred == 1:
            label = "gpt_oss"
        elif pred == 2:
            label = "llama"
        else:
            label = "not sure"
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
        #Chat GPT
        "Creativity often emerges in unexpected moments, shaped by curiosity and persistence. When people explore new ideas without fear of failure, they open the door to innovation and growth. Small experiments, even those that seem insignificant, can lead to meaningful discoveries over time. Consistency plays a crucial role, as progress is rarely the result of a single effort but rather a series of intentional steps. Learning from mistakes strengthens understanding and builds resilience. In a world that changes rapidly, adaptability becomes essential. By staying open-minded and engaged, individuals can continue to evolve, finding new ways to solve problems and express themselves effectively.",
        "On the edge of a jagged coastline stood a lighthouse that no longer served ships. Its light had gone out decades ago, yet locals claimed they sometimes saw a faint glow during storms. The structure was worn by salt and wind, its door hanging loosely on rusted hinges. Inside, spiral stairs creaked with every step, leading to a lantern room filled with dust and broken glass. No one knew who maintained it, or if anyone did at all. Still, fishermen swore the light appeared when danger approached, guiding them safely back, as if the lighthouse remembered its purpose.",
        "Imagine a planet where the sun never sets. The sky remains bright, casting endless daylight across oceans and land. At first, this might seem ideal, but life adapts in unexpected ways. Creatures evolve to create their own cycles of rest, using biological clocks instead of environmental cues. Humans living there struggle with sleep, often relying on artificial darkness to maintain routines. Over generations, culture shifts to accommodate continuous activity, blurring the line between day and night. Without darkness, people begin to miss the stars, realizing that constant light can be just as limiting as constant darkness.",

        #Gemini
        "In our modern era of constant digital stimulation, we have mistakenly come to view boredom as an enemy to be defeated. However, true creativity often requires the very emptiness we try so hard to avoid. When we fill every gap in our day—waiting for the bus, standing in line, or sitting in a quiet room—with a smartphone screen, we rob our brains of the incubation period necessary for deep thought. Boredom is the soil in which imagination grows. When the mind is forced to wander without a map, it begins to make unexpected connections and develop original ideas.",
        "In the year 2085, nature didn't grow from the soil; it was programmed. The Neon Orchard was a sprawling grid of fiber-optic trees located in the basement of a repurposed skyscraper. Each leaf was a translucent shard of glass that pulsed with a soft, cyan glow, filtering the city's recycled air through a series of chemical scrubbers. Children who had never seen a real forest would run their fingers along the warm, humming trunks, marveling at the synthetic pollen that drifted through the vents like glowing snow.",
        "We often believe that more options lead to greater freedom, yet the Paradox of Choice suggests that an abundance of paths can actually lead to paralysis and dissatisfaction. When we are presented with thirty different brands of cereal or a thousand different movies to stream, the mental energy required to make the perfect choice becomes exhausting. We fear the opportunity cost—the nagging suspicion that the path not taken was secretly better than the one we chose. To find true contentment in a world of infinite variety, one must learn the art of satisficing: choosing an option that meets our core needs and intentionally closing the door on the rest. Freedom, it turns out, is found not in having everything, but in being certain about what is enough.",

        #DeepSeek


        #Mistral

        #LLama
    ]

    # ── Run predictions ───────────────────────────────────────────────────────
    print("Loading best model...")
    results = predict(
        sample_texts,
        model_path="ai_models/best_model.joblib",
        reference_models_path="reference_models_ai.joblib"
    )
    print_results(results)
    print("\n")
    print("GNB")
    results = predict(
        sample_texts,
        model_path="ai_models/model_GNB.joblib",
        reference_models_path="reference_models_ai.joblib"
    )
    print_results(results)
    print("\n")
    print("KNN")
    results = predict(
        sample_texts,
        model_path="ai_models/model_KNN.joblib",
        reference_models_path="reference_models_ai.joblib"
    )
    print_results(results)
    print("\n")
    print("SVM")
    results = predict(
        sample_texts,
        model_path="ai_models/model_SVM.joblib",
        reference_models_path="reference_models_ai.joblib"
    )
    print_results(results)
    print("\n")
    print("MLP")
    results = predict(
        sample_texts,
        model_path="ai_models/model_MLP.joblib",
        reference_models_path="reference_models_ai.joblib"
    )
    print_results(results)
    print("\n")
    print("XGB")
    results = predict(
        sample_texts,
        model_path="ai_models/model_XGB.joblib",
        reference_models_path="reference_models_ai.joblib"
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