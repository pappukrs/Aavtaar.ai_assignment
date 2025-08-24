import os, io, json
from typing import List, Dict, Any, Tuple
import fitz  # PyMuPDF
from pdf2image import convert_from_path
import pytesseract
from PIL import Image

def extract_native_text_with_coords(pdf_path: str) -> List[Dict[str, Any]]:
    """Return list of pages; each page has words with bounding boxes and full text."""
    doc = fitz.open(pdf_path)
    pages = []
    for pno in range(len(doc)):
        page = doc[pno]
        words = page.get_text("words")  # list of tuples: x0,y0,x1,y1,"word", block, line, word_no
        text = page.get_text("text")
        word_items = []
        for x0, y0, x1, y1, w, *_ in words:
            word_items.append({"text": w, "bbox": [float(x0), float(y0), float(x1), float(y1)]})
        pages.append({"page_num": pno+1, "text": text, "words": word_items, "width": page.rect.width, "height": page.rect.height})
    doc.close()
    return pages

def ocr_scanned_pdf_with_coords(pdf_path: str, dpi: int = 200, lang: str = "eng") -> List[Dict[str, Any]]:
    """OCR each page via Tesseract, returning text plus word boxes in pixel coordinates."""
    images = convert_from_path(pdf_path, dpi=dpi)
    pages = []
    for i, img in enumerate(images):
        # hOCR to get bounding boxes
        hocr = pytesseract.image_to_pdf_or_hocr(img, extension='hocr', lang=lang)
        # fallback full text
        text = pytesseract.image_to_string(img, lang=lang)
        # Very lightweight bbox parser from hOCR
        words = []
        try:
            from bs4 import BeautifulSoup  # optional; if missing, skip boxes
            soup = BeautifulSoup(hocr, 'html.parser')
            for span in soup.select('span.ocrx_word'):
                title = span.get('title','')
                if 'bbox' in title:
                    bbox = title.split('bbox')[-1].split(';')[0].strip()
                    x0, y0, x1, y1 = [float(v) for v in bbox.split()]
                    words.append({"text": span.get_text(strip=True), "bbox": [x0,y0,x1,y1]})
        except Exception:
            pass
        pages.append({"page_num": i+1, "text": text, "words": words, "width": img.width, "height": img.height})
    return pages

def detect_scanned(pdf_path: str) -> bool:
    """Heuristic: if native text extraction is almost empty, treat as scanned."""
    try:
        doc = fitz.open(pdf_path)
        total_chars = 0
        for p in doc:
            total_chars += len(p.get_text("text").strip())
        doc.close()
        return total_chars < 30
    except Exception:
        return True

def parse_pdf(pdf_path: str, lang: str = "eng") -> Dict[str, Any]:
    """Return a dict with per-page text, word boxes, and a concatenated corpus."""
    if detect_scanned(pdf_path):
        pages = ocr_scanned_pdf_with_coords(pdf_path, lang=lang)
    else:
        pages = extract_native_text_with_coords(pdf_path)
    corpus = "\n\n".join([p["text"] for p in pages])
    return {"pdf_path": pdf_path, "pages": pages, "corpus": corpus}