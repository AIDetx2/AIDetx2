import vomm
import math
import traceback
from collections import Counter
import string
import nltk
from nltk.tokenize import word_tokenize

class Features:
    def __init__(self):
        self.reference_models = {}

    def compression_ratio(self, text:str, order=1):
        """
        Calculates compression ratio using Markov model of specified order.

        :param text: The text to compress
        :param order: Order of the Markov (PPM) model
        :return: Compression ratio (compressed bits / original bits)
        """
        if not text:
            return None
        try:
            model = vomm.ppm()
            data = [ord(char) for char in text]
            model.fit(data, d=order)
            compressed_length = -model.logpdf(data) / math.log(2)
            original_length = len(data) * 8
            return compressed_length / original_length
        except Exception as e:
            print(f"[vomm] Crash in compression_ratio: {e}", flush=True)
            traceback.print_exc()
            return None


    def nrc(self, text:str, order=1, alphabet_size=256):
        """
        Calculates NRC using pre-built reference model if available, otherwise self-reference.
        NRC(x‖y) = C(x‖y) / (|x| * log2 |A|) where y is reference text

        :param text: The text to compress
        :param order: Order of the Markov (PPM) model
        :param alphabet_size: Alphabet size (256 for full ASCII/byte range)
        :return: NRC value (float)
        """
        if not text:
            return None

        data = [ord(c) for c in text]

        # Use pre-built reference model if available, otherwise self-reference
        if order in self.reference_models:
            model = self.reference_models[order]
        else:
            # Fall back to self-reference
            model = vomm.ppm()
            model.fit(data, d=order)

        try:
            compressed_bits = -model.logpdf(data) / math.log(2)
            max_bits = len(data) * math.log2(alphabet_size)
            return compressed_bits / max_bits if max_bits > 0 else None
        except Exception as e:
            print(f"Warning: NRC calculation failed: {e}", flush=True)
            return None

    def entropy_ratio(self, text:str, order=1):
        """Calculates the ratio between Markov-based entropy and Shannon entropy for given order."""
        if not text:
            return 0

        char_counter = Counter(text)
        shannon_entropy = self.shannon_entropy(char_counter)

        markov_entropy = self.compression_ratio(text, order=order) * 8

        return markov_entropy / shannon_entropy if shannon_entropy > 0 else 0

    def shannon_entropy(self, char_counter):
        """Computes Shannon entropy using pre-computed character counter."""
        if not char_counter:
            return 0
        total_chars = sum(char_counter.values())
        return -sum((count / total_chars) * math.log2(count / total_chars) for count in char_counter.values())

    def average_word_length(self, words, word_count=None):
        """Calculates the average word length using pre-split words."""
        if not words:
            return 0
        word_count = word_count if word_count is not None else len(words)
        return sum(len(word) for word in words) / word_count

    def lexical_richness(self, words, word_count=None):
        """Computes lexical richness using pre-split words."""
        if not words:
            return 0
        word_count = word_count if word_count is not None else len(words)
        return len(set(words)) / word_count

    def average_sentence_length(self, text:str):
        """Computes average sentence length in words."""
        sentences = text.split('. ')
        words = [sentence.split() for sentence in sentences]
        return 0 if not words else sum(len(sentence) for sentence in words) / len(words)
    
    def punctuation_density(self, text:str, text_length=None):
        """Calculates the ratio of punctuation characters to total characters using cached length."""
        if not text:
            return 0
        text_length = text_length if text_length is not None else len(text)
        return sum(1 for char in text if char in string.punctuation) / text_length
    
    def repetition_rate(self, words):
        """Ratio of repeated words to total words. High in AI text."""
        if not words:
            return 0
        counts = Counter(words)
        repeated = sum(c for c in counts.values() if c > 1)
        return repeated / len(words)
    
    def bigram_repetition_rate(self, words):
        """Ratio of repeated bigrams. Captures phrase-level repetition."""
        if len(words) < 2:
            return 0
        bigrams = [(words[i], words[i+1]) for i in range(len(words) - 1)]
        counts = Counter(bigrams)
        repeated = sum(c for c in counts.values() if c > 1)
        return repeated / len(bigrams)
    
    def burstiness(self, words):
        """
        Measures how bursty word usage is (clustered vs uniform).
        B = (std - mean) / (std + mean) of inter-occurrence gaps.
        Human text tends to be more bursty than AI text.
        """
        if not words:
            return 0
        counts = Counter(words)
        # Only consider words that appear more than once
        gaps = []
        for word, count in counts.items():
            if count < 2:
                continue
            positions = [i for i, w in enumerate(words) if w == word]
            gaps.extend([positions[i+1] - positions[i] for i in range(len(positions)-1)])
        if not gaps:
            return 0
        mu, sigma = np.mean(gaps), np.std(gaps)
        return (sigma - mu) / (sigma + mu) if (sigma + mu) > 0 else 0
    
    def pos_distribution(self, text):
        """
        Returns normalized counts of key POS tags.
        Requires nltk — call nltk.download('averaged_perceptron_tagger') once.
        """
        tokens = word_tokenize(text)
        tags = nltk.pos_tag(tokens)
        counts = Counter(tag for _, tag in tags)
        total = len(tags) if tags else 1
        # Key tags: nouns, verbs, adjectives, adverbs, pronouns
        key_tags = ['NN', 'NNS', 'NNP', 'VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ',
                    'JJ', 'RB', 'PRP', 'DT', 'IN']
        return {tag: counts.get(tag, 0) / total for tag in key_tags}
    
    #Not sure if it is relevant but I will add it anyway
    def sentence_length_variance(self, text):
        """
        Variance in sentence lengths. AI text tends to have lower variance
        (more uniform sentence structure).
        """
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        if len(sentences) < 2:
            return 0
        lengths = [len(s.split()) for s in sentences]
        return float(np.var(lengths))

