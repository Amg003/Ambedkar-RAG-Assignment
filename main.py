import os
import json
import requests
from typing import List, Tuple
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.neighbors import NearestNeighbors

# ---------- Config ----------
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "mistral"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
TOP_K = 3

# Persistence files
CHUNKS_FILE = "chunks.json"
EMBS_FILE = "embeddings.npy"
# ----------------------------

def load_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    texts = []
    for page in reader.pages:
        txt = page.extract_text()
        if txt:
            texts.append(txt)
    return "\n\n".join(texts).strip()

def load_source_text() -> str:
    if os.path.exists("speech.txt"):
        print("Loading speech.txt")
        return open("speech.txt", "r", encoding="utf-8").read()
    elif os.path.exists("speech.pdf"):
        print("Extracting from speech.pdf ...")
        txt = load_text_from_pdf("speech.pdf")
        with open("speech.txt", "w", encoding="utf-8") as f:
            f.write(txt)
        print("Saved speech.txt for reuse.")
        return txt
    else:
        raise FileNotFoundError("Place speech.pdf or speech.txt in this folder.")

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
        if start < 0:
            start = 0
    return [c for c in chunks if c]

def build_embeddings_and_save(chunks: List[str], model: SentenceTransformer) -> np.ndarray:
    print(f"Computing embeddings for {len(chunks)} chunks...")
    # encode returns numpy array
    embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True, batch_size=64)
    # persist
    np.save(EMBS_FILE, embeddings)
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"Saved {EMBS_FILE} and {CHUNKS_FILE}.")
    return embeddings

def load_embeddings_and_chunks() -> Tuple[List[str], np.ndarray]:
    if not os.path.exists(CHUNKS_FILE) or not os.path.exists(EMBS_FILE):
        return None, None
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    embeddings = np.load(EMBS_FILE)
    return chunks, embeddings

def ensure_index(embeddings: np.ndarray) -> NearestNeighbors:
    # Use cosine similarity -> use metric='cosine'
    nbrs = NearestNeighbors(n_neighbors=TOP_K, metric="cosine").fit(embeddings)
    return nbrs

def retrieve_top_k(query: str, model: SentenceTransformer, nbrs: NearestNeighbors, chunks: List[str], k: int = TOP_K):
    q_emb = model.encode([query], convert_to_numpy=True)[0]
    # sklearn returns distances; for cosine metric, distance in [0,2]
    dists, idxs = nbrs.kneighbors([q_emb], n_neighbors=k, return_distance=True)
    idxs = idxs[0].tolist()
    dists = dists[0].tolist()
    docs = [chunks[i] for i in idxs]
    return docs, dists

def call_ollama(prompt: str, model: str = OLLAMA_MODEL) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
    except Exception as e:
        return f"[Ollama request failed] {e}"
    try:
        data = resp.json()
        # common: data['response'] or data['results'] etc.
        if isinstance(data, dict) and "response" in data:
            return data["response"]
        # fallback: pretty print json
        return json.dumps(data, indent=2)
    except Exception:
        return resp.text

def build_prompt_with_context(question: str, docs: List[str]) -> str:
    context = "\n\n---\n\n".join(docs)
    prompt = (
        "You are a helpful assistant. Answer the question ONLY using the context below.\n"
        "If the answer is not present, say 'I don't know based on the provided text.'\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nAnswer concisely."
    )
    return prompt

def main():
    print("Loading embedding model...")
    model = SentenceTransformer(EMBED_MODEL_NAME)

    print("Loading source text...")
    text = load_source_text()

    # Try to load persisted chunks+embeddings
    chunks, embeddings = load_embeddings_and_chunks()
    if chunks is None or embeddings is None:
        print("No saved embeddings found — creating new chunks & embeddings.")
        chunks = chunk_text(text)
        embeddings = build_embeddings_and_save(chunks, model)
    else:
        print(f"Loaded {len(chunks)} chunks and embeddings from disk.")

    # Build index
    nbrs = ensure_index(embeddings)
    print("\nSystem ready. Type a question (or 'exit').\n")

    while True:
        q = input("Question: ").strip()
        if q.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        docs, dists = retrieve_top_k(q, model, nbrs, chunks, k=TOP_K)
        print(f"\nRetrieved {len(docs)} chunks (distances: {dists})")
        prompt = build_prompt_with_context(q, docs)
        print("\nCalling Ollama...")
        answer = call_ollama(prompt)
        print("\nAnswer:\n", answer)
        print("\n" + "-"*60 + "\n")

if __name__ == "__main__":
    main()
