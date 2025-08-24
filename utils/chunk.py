from typing import List, Dict, Any
import re

def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def sliding_window_chunks(text: str, max_tokens: int = 300, overlap: int = 60) -> List[str]:
    """Token-agnostic simple splitter based on words; adjusts by word count approx."""
    words = text.split()
    if not words:
        return []
    step = max(1, max_tokens - overlap)
    chunks = []
    for i in range(0, len(words), step):
        chunk_words = words[i:i+max_tokens]
        if not chunk_words:
            break
        chunks.append(normalize_ws(" ".join(chunk_words)))
        if i + max_tokens >= len(words):
            break
    return chunks

def build_chunk_units(doc_meta: Dict[str, Any], max_tokens=300, overlap=60) -> List[Dict[str, Any]]:
    chunks = sliding_window_chunks(doc_meta["corpus"], max_tokens, overlap)
    out = []
    for idx, ch in enumerate(chunks):
        out.append({
            "chunk_id": f"{doc_meta['pdf_path']}::chunk::{idx}",
            "text": ch,
            "source": doc_meta["pdf_path"],
        })
    return out