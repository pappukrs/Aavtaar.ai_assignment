import os
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
from dotenv import load_dotenv

from utils.pdf_ingest import parse_pdf
from utils.chunk import build_chunk_units
from utils.embeddings import EmbeddingModel
from utils.index import FaissIndex
from utils.retriever import retrieve
from utils.highlight import match_snippet_boxes

import numpy as np
import fitz
import base64

load_dotenv()

app = FastAPI(title="Local RAG API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

INDEX_DIR = os.getenv("INDEX_DIR", "data/index")
PDF_DIR = os.getenv("PDF_DIR", "data/pdfs")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

os.makedirs(INDEX_DIR, exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)

_embedder = EmbeddingModel(EMBED_MODEL)
_index = None

def load_index():
    global _index
    if _index is None:
        # dimension known after first embed; bootstrap with 384 (MiniLM)
        _index = FaissIndex(dim=384, index_dir=INDEX_DIR)
        _index.load()
    return _index

class QueryRequest(BaseModel):
    query: str
    top_k: int = 4

@app.post("/ingest")
async def ingest_endpoint(files: List[UploadFile] = File(...)):
    texts, metas = [], []
    for f in files:
        path = os.path.join(PDF_DIR, f.filename)
        with open(path, 'wb') as out:
            out.write(await f.read())
        meta = parse_pdf(path)
        chunks = build_chunk_units(meta)
        for ch in chunks:
            texts.append(ch['text'])
            metas.append(ch)
    if not texts:
        return {"status": "no_content"}
    vecs = _embedder.embed(texts)
    index = load_index()
    index.add(vecs, metas)
    index.save()
    return {"status": "ok", "chunks": len(texts)}

@app.post("/query")
async def query_endpoint(req: QueryRequest):
    index = load_index()
    results = retrieve(index, _embedder, req.query, k=req.top_k)
    # Generate answer with simple extractive approach (local, deterministic)
    # Choose top chunk as "answer"; in practice, call LLM with context.
    answer = results[0]['text'] if results else "No answer found."

    # Build citation highlighting for top-1
    citation = {}
    if results:
        src = results[0]['source']
        snippet = results[0]['text']
        # naive: search which page contains snippet tokens
        try:
            doc = fitz.open(src)
            best_page = 1
            best_hits = 0
            tokens = [t for t in snippet.split() if len(t) > 3]
            for pno in range(len(doc)):
                text = doc[pno].get_text("text").lower()
                hits = sum(t.lower() in text for t in tokens[:30])
                if hits > best_hits:
                    best_hits = hits
                    best_page = pno+1
            doc.close()
            boxes = match_snippet_boxes(src, best_page, snippet)
            citation = {
                "pdf_path": src,
                "page_num": best_page,
                "boxes": boxes,
            }
        except Exception as e:
            citation = {"error": str(e)}
    return {"answer": answer, "citations": results, "highlight": citation}