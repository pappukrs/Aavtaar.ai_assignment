import os, argparse, json
from utils.pdf_ingest import parse_pdf
from utils.chunk import build_chunk_units
from utils.embeddings import EmbeddingModel
from utils.index import FaissIndex

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdfs', required=True, help='Folder with PDFs')
    ap.add_argument('--index', required=True, help='Folder to save index')
    ap.add_argument('--embed_model', default='sentence-transformers/all-MiniLM-L6-v2')
    args = ap.parse_args()

    pdf_dir = args.pdfs
    idx_dir = args.index
    embedder = EmbeddingModel(args.embed_model)

    all_chunks, texts = [], []
    for fname in os.listdir(pdf_dir):
        if not fname.lower().endswith('.pdf'): 
            continue
        path = os.path.join(pdf_dir, fname)
        meta = parse_pdf(path)
        chunks = build_chunk_units(meta)
        for ch in chunks:
            all_chunks.append(ch)
            texts.append(ch['text'])

    if not texts:
        print('No PDFs or empty content.')
        return

    vecs = embedder.embed(texts)
    index = FaissIndex(dim=vecs.shape[1], index_dir=idx_dir)
    index.add(vecs, all_chunks)
    index.save()
    print(f'Indexed {len(texts)} chunks into {idx_dir}')

if __name__ == '__main__':
    main()