from typing import List

class OverlappingWindow:
    """
    Overlapping sliding window for text detection.
    """

    def __init__(self, model, block_size: int, stride: int):
        """
        :param model: trained ML model to predict block labels
        :param block_size: number of words per block
        :param stride: number of words to slide each time
        """
        self.model = model
        self.block_size = block_size
        self.stride = stride

    def split_text(self, text: str) -> List[str]:
        """
        Split text into overlapping blocks.
        """
        words = text.split()
        if len(words) < self.block_size:
            return []

        blocks = []
        for i in range(0, len(words) - self.block_size + 1, self.stride):
            blocks.append(" ".join(words[i:i + self.block_size]))
        return blocks

    def predict(self, text: str):
        """
        Predict labels for each block and aggregate for document.
        """
        blocks = self.split_text(text)
        predictions = [self.model.predict([b])[0] for b in blocks]

        # Weighted or simple majority aggregation
        doc_label = max(set(predictions), key=predictions.count)
        return {
            "blocks": [{"text": b, "prediction": p} for b, p in zip(blocks, predictions)],
            "document_prediction": doc_label
        }