import sys
from pathlib import Path
import re

import chromadb
import ollama
from pypdf import PdfReader

COURS_DIR = Path("data/cours")
DB_DIR = "data/chroma_db"
COLLECTION = "linux_cours"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 800      # caractères par morceau
CHUNK_OVERLAP = 150   # chevauchement entre morceaux


def extract_pages(pdf_path):
    """Étape 1 : lit le PDF page par page."""
    reader = PdfReader(pdf_path)
    for num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            yield num, text


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Étape 2 : découpe en chunks avec chevauchement."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [c for c in chunks if len(c) > 50]


def embed(texts):
    """Étape 3 : transforme des textes en embeddings (via Ollama)."""
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    return response["embeddings"]


def get_collection(reset=False):
    client = chromadb.PersistentClient(path=DB_DIR)
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def ingest():
    """Étapes 1 à 4 : lecture, découpage, embeddings, stockage."""
    collection = get_collection(reset=True)
    pdfs = sorted(COURS_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"Aucun PDF trouvé dans {COURS_DIR}")
        return

    for pdf in pdfs:
        print(f"\n>>> {pdf.name}")
        ids, docs, metas = [], [], []
        for page_num, text in extract_pages(pdf):
            if looks_like_index(text):      # ← on saute index / sommaire
                continue
            for j, chunk in enumerate(split_text(text)):
                ids.append(f"{pdf.stem}-p{page_num}-c{j}")
                docs.append(chunk)
                metas.append({"source": pdf.name, "page": page_num})

        print(f"    {len(docs)} chunks à traiter...")
        batch = 32
        for i in range(0, len(docs), batch):
            collection.add(
                ids=ids[i:i + batch],
                documents=docs[i:i + batch],
                metadatas=metas[i:i + batch],
                embeddings=embed(docs[i:i + batch]),
            )
            print(f"    {min(i + batch, len(docs))}/{len(docs)}", end="\r")
        print("\n    Terminé.")

    print(f"\nTotal en base : {collection.count()} chunks")


def search(question, k=4):
    """Étape 6 : test de la recherche."""
    collection = get_collection()
    result = collection.query(query_embeddings=embed([question]), n_results=k)
    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        print(f"\n--- {meta['source']} | page {meta['page']} | distance {dist:.3f}")
        print(doc[:400])


def looks_like_index(text):
    """Détecte les pages d'index / table des matières."""
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 10:
        return False
    # lignes qui finissent par des numéros de page (ex: "chmod command, 85, 96")
    with_numbers = sum(1 for l in lines if re.search(r"[\d–-]+\s*$", l))
    return with_numbers / len(lines) > 0.6

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--test":
        search(" ".join(sys.argv[2:]))
    else:
        ingest()