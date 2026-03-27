# Features

- Compression Ratio
- NRC(implementação errada)-> Usar usar contexto 1/2
- Entropy Ratio
- Shannon Entropy
- Average word length
- Lexical Richness
- Average Sentence Length
- Punctuation Density
- Repetition Rate
- Bigram Repetition Rate
- Burstiness(Measures how bursty word usage is (clustered vs uniform))
- POS tags distribution
- Sentence Length Variance
- Hapax Ratio: words that appear exactly once in a text.
- Uncommon Word Ratio
- Zipf Deviation: It measures how much a text's actual word frequency distribution deviates from the ideal Zipf distribution, using KL divergence.
- Perplexity
- Lexical density
- Semantic Coherence (measures how smoothly a text flows semantically from sentence to sentence. The hypothesis is that AI text maintains suspiciously uniform coherence — every sentence connects naturally to the next because the model always generates high-probability continuations. Human text is more erratic )




# Possible Features

- NCD(mas é para comparar 2 texos(calcula a similariedade entre 2 textos))
- Hedge Words()
- Transitional phrase density("furthermore","moreover","additionally","however",...)


# Features that need models(should they be removed?)

- **semantic_similarity_to_reference** : converts the entire text into a single embedding vector, then computes cosine similarity against your reference corpus embeddings.

- **semantic_coherence** : converts each sentence into an embedding vector, then computes cosine similarity between consecutive sentence pairs.