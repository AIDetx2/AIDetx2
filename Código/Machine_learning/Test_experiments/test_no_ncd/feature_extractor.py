import pandas as pd
import numpy as np
from nltk.tokenize import word_tokenize
from features import Features
from collections import Counter

class FeatureExtractor:
    def __init__(self, reference_models=None, st_model_name="all-MiniLM-L6-v2"):
        self.feat = Features()
        
        # Load sentence-BERT once (expensive to reload per text)
        #self.st_model = SentenceTransformer(st_model_name)
        
        # Inject pre-built PPM reference models if provided
        self.reference_models = reference_models or {}
        
        # Reference embeddings for semantic similarity (set after init)
        self.ai_reference_embeddings   = None
        self.human_reference_embeddings = None

    def extract(self, text: str) -> dict:
        """Extract all features from a single text. Returns a flat dict."""
        
        # Pre-compute shared objects once (avoid recomputing per feature)
        words       = word_tokenize(text.lower())
        word_count  = len(words)
        text_length = len(text)
        char_counter = Counter(text)

        features = {}

        # ── Compression ───────────────────────────────────────────────────
        features["compression_ratio_1"] = self.feat.compression_ratio(text)
        #features["compression_ratio_2"] = self.feat.compression_ratio(text, order=2)
        features["perplexity_1"]        = self.feat.perplexity(text, order=1)

        """ # ── NCD ───────────────────────────────────────────────────────────
        if "human_bytes" in self.reference_models:
            features["ncd_human"] = self.feat.ncd(
                text, self.reference_models["human_bytes"], compressor="lzma"
            )
        if "ai_bytes" in self.reference_models:
            features["ncd_ai"] = self.feat.ncd(
                text, self.reference_models["ai_bytes"], compressor="lzma"
            )
        if features.get("ncd_human") is not None and features.get("ncd_ai") is not None:
            features["ncd_diff"] = features["ncd_human"] - features["ncd_ai"]

        # ── NCSD ──────────────────────────────────────────────────────────
        if "human_bytes" in self.reference_models:
            features["ncsd_human"] = self.feat.ncsd(
                text, self.reference_models["human_bytes"], compressor="lzma"
            )
        if "ai_bytes" in self.reference_models:
            features["ncsd_ai"] = self.feat.ncsd(
                text, self.reference_models["ai_bytes"], compressor="lzma"
            )
        if features.get("ncsd_human") is not None and features.get("ncsd_ai") is not None:
            features["ncsd_diff"] = features["ncsd_human"] - features["ncsd_ai"]  """

        """ # ── NRC (trained ZstdCompressionDict object) ──────────────────────
        if "human_dict" in self.reference_models:
            features["nrc_human_1"] = self.feat.nrc(
                text, self.reference_models["human_dict"], level=3
            )
            features["nrc_human_2"] = self.feat.nrc(
                text, self.reference_models["human_dict"], level=9
            )
        if "ai_dict" in self.reference_models:
            features["nrc_ai_1"] = self.feat.nrc(
                text, self.reference_models["ai_dict"], level=3
            )
            features["nrc_ai_2"] = self.feat.nrc(
                text, self.reference_models["ai_dict"], level=9
            )

        for i in ["1", "2"]:
            h = features.get(f"nrc_human_{i}")
            a = features.get(f"nrc_ai_{i}")
            if h is not None and a is not None:
                features[f"nrc_diff_{i}"] = h - a """

        # ── Entropy ───────────────────────────────────────────────────────
        char_counter = Counter(text)
        features["shannon_entropy"] = self.feat.shannon_entropy(char_counter)
        features["entropy_ratio_1"] = self.feat.entropy_ratio(text, order=1)

        # ── Lexical ───────────────────────────────────────────────────────
        features["avg_word_length"]          = self.feat.average_word_length(words, word_count)
        features["lexical_richness"]         = self.feat.lexical_richness(words, word_count)
        features["lexical_density"]          = self.feat.lexical_density(words)
        features["hapax_ratio"]              = self.feat.hapax_ratio(words)
        features["uncommon_word_ratio"]      = self.feat.uncommon_word_ratio(words)
        features["zipf_deviation"]           = self.feat.zipf_deviation(words)
        features["vocabulary_richness_per100"] = self.feat.vocabulary_richness_per100(words)

        # ── Structural ────────────────────────────────────────────────────
        features["avg_sentence_length"]    = self.feat.average_sentence_length(text)
        features["sentence_length_variance"] = self.feat.sentence_length_variance(text)
        features["punctuation_density"]    = self.feat.punctuation_density(text, text_length)

        # ── Repetition ────────────────────────────────────────────────────
        features["repetition_rate"]       = self.feat.repetition_rate(words)
        features["bigram_repetition_rate"] = self.feat.bigram_repetition_rate(words)
        features["burstiness"]            = self.feat.burstiness(words)

        # ── Syntactic ─────────────────────────────────────────────────────
        pos = self.feat.pos_distribution(text)
        for tag, val in pos.items():
            features[f"pos_{tag}"] = val

        # ── AI-specific markers ───────────────────────────────────────────
        features["hedge_word_ratio"]        = self.feat.hedge_word_ratio(words)
        features["transition_phrase_density"] = self.feat.transition_phrase_density(text)

        # ── Readability ───────────────────────────────────────────────────
        readability = self.feat.readability_scores(text)
        features.update(readability)

        # ── Semantic (embedding-based) ────────────────────────────────────
        #coherence = self.feat.semantic_coherence(text, model=self.st_model)
        #features["coherence_mean"]     = coherence["coherence_mean"]
        #features["coherence_variance"] = coherence["coherence_variance"]

        #if self.ai_reference_embeddings is not None:
        #    features["sim_to_ai"] = self.feat.semantic_similarity_to_reference(
        #        text, self.ai_reference_embeddings, model=self.st_model
        #    )
        #if self.human_reference_embeddings is not None:
        #    features["sim_to_human"] = self.feat.semantic_similarity_to_reference(
        #        text, self.human_reference_embeddings, model=self.st_model
        #    )

        return features

    def extract_dataframe(self, texts: list, labels: list = None) -> pd.DataFrame:
        """Extract features for a list of texts. Returns a DataFrame."""
        rows = []
        for i, text in enumerate(texts):
            if i % 50 == 0:
                print(f"  Extracting features: {i}/{len(texts)}", flush=True)
            rows.append(self.extract(text))
        
        df = pd.DataFrame(rows)
        if labels is not None:
            df["label"] = labels
        return df