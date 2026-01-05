from typing import List


class SimpleEmbedding:
    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return [[float(len(t))] for t in texts]
