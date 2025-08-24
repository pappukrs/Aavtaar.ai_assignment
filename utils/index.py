import os, json
from typing import List, Dict, Any, Tuple
import faiss
import numpy as np

class FaissIndex:
    def __init__(self, dim: int, index_dir: str):
        self.dim = dim
        self.index_dir = index_dir
        os.makedirs(index_dir, exist_ok=True)
        self.index_path = os.path.join(index_dir, "faiss.index")
        self.meta_path = os.path.join(index_dir, "meta.jsonl")
        self.index = faiss.IndexFlatIP(dim)

    def add(self, vectors: np.ndarray, metas: List[Dict[str, Any]]):
        assert vectors.shape[1] == self.dim
        self.index.add(vectors.astype('float32'))
        with open(self.meta_path, "a", encoding="utf-8") as f:
            for m in metas:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    def save(self):
        faiss.write_index(self.index, self.index_path)

    def load(self):
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)

    def search(self, query_vec: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        D, I = self.index.search(query_vec.astype('float32'), k)
        metas = []
        if os.path.exists(self.meta_path):
            with open(self.meta_path, encoding="utf-8") as f:
                lines = f.readlines()
            for idx in I[0]:
                if idx >= 0 and idx < len(lines):
                    metas.append(json.loads(lines[idx]))
                else:
                    metas.append({})
        return D, I, metas