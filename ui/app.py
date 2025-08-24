import os, json, requests, base64
import streamlit as st
from PIL import Image, ImageDraw

API = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Local RAG over PDFs", layout="wide")
st.title("📄🔎 Local RAG over PDFs with Evidence Highlighting")


with st.sidebar:
    st.header("Ingest PDFs")
    files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    if files and st.button("Ingest"):
        files_payload = [("files", (f.name, f.read(), "application/pdf")) for f in files]
        r = requests.post(f"{API}/ingest", files=files_payload, timeout=300)
        st.success(r.json())

query = st.text_input("Ask a question about your PDFs:", "What is the main conclusion?")

if st.button("Ask"):
    with st.spinner("Retrieving..."):
        r = requests.post(f"{API}/query", json={"query": query, "top_k": 4}, timeout=120).json()
    st.subheader("Answer")
    st.write(r.get("answer", ""))

    st.subheader("Citations (Top Passages)")
    for i, c in enumerate(r.get("citations", []), 1):
        with st.expander(f"Source {i}: {os.path.basename(c.get('source',''))}  (score={c.get('score',0):.3f})"):
            st.write(c.get("text", ""))

    hl = r.get("highlight", {})
    if hl and hl.get("pdf_path") and hl.get("boxes"):
        st.subheader("Evidence Highlight Preview")
        try:
            import fitz
            doc = fitz.open(hl["pdf_path"])
            page = doc[hl["page_num"]-1]
            pix = page.get_pixmap(dpi=150)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            draw = ImageDraw.Draw(img)
            for (x0,y0,x1,y1) in hl["boxes"]:
                draw.rectangle([x0,y0,x1,y1], outline=255, width=3)
            st.image(img, caption=f"{os.path.basename(hl['pdf_path'])} — page {hl['page_num']}", use_column_width=True)
            doc.close()
        except Exception as e:
            st.warning(f"Preview error: {e}")