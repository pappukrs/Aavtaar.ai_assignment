from typing import List, Dict, Any
import numpy as np

def retrieve(index, embedder, query: str, k: int = 5):
    qv = embedder.embed([query])
    D, I, metas = index.search(qv, k=k)
    results = []
    for score, meta in zip(D[0].tolist(), metas):
        meta = dict(meta or {})
        meta["score"] = float(score)
        results.append(meta)
    # simple rerank by score
    return sorted(results, key=lambda x: x.get("score", 0), reverse=True)