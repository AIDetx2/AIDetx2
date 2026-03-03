# pipeline.py — WITHOUT precompute (bad)
def extract(text):
    return {
        "lexical_richness": f.lexical_richness(text.split()),      # split #1
        "avg_word_len":     f.average_word_length(text.split()),   # split #2
        "repetition_rate":  f.repetition_rate(text.split()),       # split #3
        "punct_density":    f.punctuation_density(text),
        "shannon":          f.shannon_entropy(Counter(text)),       # Counter #1
        "entropy_ratio":    f.entropy_ratio(text),  # builds ANOTHER Counter internally
    }

# pipeline.py — WITH precompute (good)
def extract(text):
    p = f.precompute(text)  # split and count ONCE

    return {
        "lexical_richness": f.lexical_richness(p["words"], p["word_count"]),
        "avg_word_len":     f.average_word_length(p["words"], p["word_count"]),
        "repetition_rate":  f.repetition_rate(p["words"]),
        "punct_density":    f.punctuation_density(p["text"], p["text_length"]),
        "shannon":          f.shannon_entropy(p["char_counter"]),
        "entropy_ratio":    f.entropy_ratio(p["text"]),  # still needs text for vomm
    }