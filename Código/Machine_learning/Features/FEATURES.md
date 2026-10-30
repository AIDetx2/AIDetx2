# AIDetx2 – Features

This document describes the features implemented in the AIDetx2 feature extraction framework for the binary AI-text detection and multiclass LLM attribution tasks.

The extracted features are organized into four main categories according to the type of linguistic or statistical information they capture.

## Feature Categories

### 1. Information Theory and Compression

These features capture statistical properties of text and its relationship with reference corpora using information theory and compression-based measures.

| Feature | Description |
|---|---|
| `compression_ratio_1` | Ratio of compressed to original UTF-8 text size using Zstandard. |
| `perplexity_1` | Lightweight approximation of text predictability derived from the compression ratio. |
| `ncd_human` | Normalized Compression Distance between the text and the human reference corpus. |
| `ncd_ai` | Normalized Compression Distance between the text and the AI reference corpus. |
| `ncd_diff` | Difference between human and AI NCD scores. |
| `ncsd_human` | Normalized Conditional Sufficient Distance to the human reference corpus; lower values indicate a better fit. |
| `ncsd_ai` | Normalized Conditional Sufficient Distance to the AI reference corpus; lower values indicate a better fit. |
| `ncsd_diff` | Difference between human and AI NCSD scores. |
| `shannon_entropy` | Character-level Shannon entropy measuring uncertainty in the character distribution. |
| `entropy_ratio_1` | Ratio between compression-based entropy and character-level Shannon entropy. |

### 2. Lexical and Vocabulary

These features characterize vocabulary usage, lexical diversity, and word frequency within a text.

| Feature | Description |
|---|---|
| `lexical_richness` | Ratio of unique words to total words, measuring vocabulary diversity. |
| `lexical_density` | Proportion of content words relative to all words. |
| `uncommon_word_ratio` | Proportion of words whose frequency in an English-language corpus falls below a predefined threshold. |
| `hapax_ratio` | Proportion of words occurring exactly once in the text. |
| `vocabulary_richness_per100` | Number of unique words among the first 100 words, or all words if the text is shorter. |

### 3. Structural and Repetition

These features capture text structure, sentence-level variation, punctuation usage, and repetitive patterns.

| Feature | Description |
|---|---|
| `avg_sentence_length` | Average number of words per sentence. |
| `sentence_length_variance` | Variance in the number of words per sentence. |
| `punctuation_density` | Ratio of punctuation characters to total characters. |
| `repetition_rate` | Proportion of word occurrences belonging to words that appear more than once. |
| `bigram_repetition_rate` | Proportion of consecutive word pairs involved in repeated bigram patterns. |
| `burstiness` | Variability in the distances between consecutive occurrences of repeated words. |

### 4. Readability

These features estimate the readability and linguistic complexity of a text using established readability formulas.

| Feature | Description |
|---|---|
| `flesch_reading_ease` | Readability score based on sentence length and syllable count; higher values indicate easier text. |
| `gunning_fog` | Estimates the years of formal education needed to understand a text; higher values indicate greater difficulty. |
| `smog_index` | Estimates the education level required to understand a text, primarily using polysyllabic word frequency. |

## Summary

The feature extraction framework implements **28 features** across four categories:

| Category | Number of Features |
|---|---:|
| Information Theory and Compression | 10 |
| Lexical and Vocabulary | 5 |
| Structural and Repetition | 6 |
| Readability | 3 |
| **Total** | **24** |

These features are used to construct the input representations for the traditional ML classifiers employed in AIDetx2, supporting both binary AI-text detection and multiclass LLM attribution.

The feature extraction framework is designed to capture complementary characteristics of text, combining compression-based measurements, lexical statistics, structural patterns, and readability indicators.