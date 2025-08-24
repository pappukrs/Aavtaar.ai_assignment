from typing import Dict, Any, List, Tuple
import fitz

def match_snippet_boxes(pdf_path: str, page_num: int, snippet: str, max_words:int=8) -> List[List[float]]:
    """Very simple token match: find words from snippet on the page and collect their boxes."""
    doc = fitz.open(pdf_path)
    page = doc[page_num-1]
    words = page.get_text("words")
    tokens = [t for t in snippet.split() if len(t) > 2]
    boxes = []
    for x0,y0,x1,y1,w,*_ in words:
        if any(w.lower().startswith(t.lower()) for t in tokens[:max_words]):
            boxes.append([float(x0), float(y0), float(x1), float(y1)])
    doc.close()
    return boxes

def union_boxes(boxes: List[List[float]]) -> List[List[float]]:
    # Return as-is; UI can draw multiple small boxes for clarity
    return boxes