# End-to-End Local RAG System (PDF QA with Evidence Highlighting)

This repo contains a local, open‑source RAG stack that ingests mixed PDFs (native + scanned), performs chunking + embeddings + vector indexing, retrieves relevant chunks, and answers questions **with citations and exact evidence highlights on the source pages**.

## Stack (Local/Open Source)
- **LLM**: Use **Ollama** (e.g., `llama3.1:8b`) or plug your own local HTTP endpoint.
- **Embeddings**: `sentence-transformers` (default: `all-MiniLM-L6-v2`).
- **Vector Index**: **FAISS** (local disk).
- **PDF Parsing**: **PyMuPDF** for native text and coordinates.
- **OCR**: **Tesseract** via `pytesseract` + `pdf2image` for scanned pages.
- **API**: **FastAPI** for ingestion and QA endpoints.
- **UI**: **Streamlit** chat over selected PDFs with live citations & highlight previews.
- **Eval** (optional): `ragas` for answer faithfulness/retrieval metrics.

> Works entirely offline after you install system deps (Tesseract + Poppler for `pdf2image`).

---

## Quick Start

### 0) System prerequisites
- Install **Tesseract** (Linux: `sudo apt install tesseract-ocr`; macOS: `brew install tesseract`; Windows: use official installer).
- Install **Poppler** for `pdf2image` (Linux: `sudo apt install poppler-utils`; macOS: `brew install poppler`; Windows: download binaries and add to PATH).
- (Optional) Install **Ollama** and pull a model: `ollama pull llama3.1:8b`

### 1) Create venv & install requirements
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Configure
Copy `.env.example` to `.env` and tweak (Ollama endpoint, model, index dir etc.).

### 3) Ingest PDFs
Put PDFs into `data/pdfs/` then run:
```bash
python ingest.py --pdfs data/pdfs --index data/index
```

### 4) Run API
```bash
uvicorn rag_service:app --host 0.0.0.0 --port 8000 --reload
```

### 5) Run UI
```bash
streamlit run ui/app.py
```
Open the UI (URL printed in terminal), select PDFs, ask a question, and click a citation to see the highlighted snippet.

### 6) Demo Script (for screen recording)
1. Start API and UI as above.
2. Click **Ingest PDFs** in UI (or run `ingest.py` CLI).
3. Ask: “What’s the main conclusion?”
4. Click the citation → a preview image shows the page with highlight boxes around the exact evidence.

---

## Project Layout
```
.
├─ ingest.py                 # CLI for ingestion
├─ rag_service.py            # FastAPI app: /ingest, /query
├─ ui/
│  └─ app.py                 # Streamlit chat UI
├─ utils/
│  ├─ pdf_ingest.py          # parse native text + OCR for scanned
│  ├─ chunk.py               # semantic overlap & layout-aware chunks
│  ├─ embeddings.py          # SentenceTransformers + caching
│  ├─ index.py               # FAISS index wrapper
│  ├─ retriever.py           # hybrid retriever + scoring
│  └─ highlight.py           # map answer spans to page coords
├─ data/
│  ├─ pdfs/                  # drop your PDFs here
│  └─ index/                 # faiss + metadata
├─ .env.example
├─ requirements.txt
├─ README.md
└─ docs/
   ├─ HLD.docx
   └─ HLD.pdf
```

## Notes on Highlighting
- For **native PDFs**: PyMuPDF returns per-word bounding boxes; we match tokens from retrieved snippet to page words and union overlapping boxes.
- For **scanned**: run OCR per page with **Tesseract hOCR**, parse bounding boxes, and align with snippet terms.
- The API returns `page_num`, `bbox_list` (x0, y0, x1, y1 in pixels), and a preview image path you can render in the UI.

## Metrics (optional)
- **Retriever Recall@k** on a small labeled set.
- **Answer Faithfulness** (RAGAS).
- **Latency** (ingest time, retrieval time, generation time).

## License
MIT