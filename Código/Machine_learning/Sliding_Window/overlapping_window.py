from typing import List

class OverlappingWindow:
    def __init__(self, model, extractor, block_size: int, stride: int):
        self.model = model
        self.extractor = extractor
        self.block_size = block_size
        self.stride = stride # Number of words to move the window for the next block

    def split_text(self, text: str) -> List[str]:
        words = text.split()
        if len(words) < self.block_size:
            return []

        return [
            " ".join(words[i:i + self.block_size])
            for i in range(0, len(words) - self.block_size + 1, self.stride)
        ]

    def predict(self, text: str):
        blocks = self.split_text(text)

        if not blocks:
            return {"blocks": [], "document_prediction": None}

        features = self.extractor.extract_dataframe(blocks, [0] * len(blocks))

        if "label" in features.columns:
            features = features.drop(columns=["label"])

        predictions = self.model.predict(features)

        doc_label = max(set(predictions), key=list(predictions).count)

        return {
            "blocks": [
                {"text": b, "prediction": int(p)}
                for b, p in zip(blocks, predictions)
            ],
            "document_prediction": int(doc_label)
        }