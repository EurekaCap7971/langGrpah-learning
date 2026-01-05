from typing import List, Tuple


class LocalFaiss:
    def __init__(self) -> None:
        self.vectors: List[List[float]] = []
        self.payloads: List[str] = []

    def add(self, vecs: List[List[float]], payloads: List[str]) -> None:
        if not vecs or not payloads:
            return
        self.vectors.extend(vecs)
        self.payloads.extend(payloads)

    def query(self, vec: List[float], k: int) -> List[Tuple[str, float]]:
        if not self.vectors:
            return []
        scores = []
        for i, v in enumerate(self.vectors):
            diff = abs(v[0] - vec[0])
            scores.append((self.payloads[i], 1.0 / (1.0 + diff)))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]
