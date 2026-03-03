import pandas as pd
import numpy as np
from nltk.tokenize import word_tokenize
from sentence_transformers import SentenceTransformer
from features import Features



class FeatureExtractor:
    def __init__(self, reference_models=None, st_model_name="all-MiniLM-L6-v2"):
        self.feat = Features()
        
        # Load sentence-BERT once (expensive to reload per text)
        self.st_model = SentenceTransformer(st_model_name)
        
        # Inject pre-built PPM reference models if provided
        if reference_models:
            self.feat.reference_models = reference_models
        
        # Reference embeddings for semantic similarity (set after init)
        self.ai_reference_embeddings   = None
        self.human_reference_embeddings = None
        
    def extract_features(self):
        return 0