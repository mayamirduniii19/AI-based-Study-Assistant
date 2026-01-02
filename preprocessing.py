import os
import re
import faiss
import pickle
from sentence_transformers import SentenceTransformer
import fitz  # PyMuPDF
from pathlib import Path

def load_documents(data_path):
    """
    Loads text from a file or all files in a directory.
    Supports .txt and .pdf files.
    """
    docs = []
    data_path = Path(data_path)
    if data_path.is_file():
        files = [data_path]
    elif data_path.is_dir():
        files = list(data_path.iterdir())
    else:
        raise ValueError(f"Invalid path: {data_path}")

    for file_path in files:
        if file_path.suffix.lower() == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                docs.append(f.read())
        elif file_path.suffix.lower() == ".pdf":
            text = ""
            pdf = fitz.open(file_path)
            for page in pdf:
                text += page.get_text()
            docs.append(text)
    return docs

def simple_chunk_text(text, chunk_size=1000, chunk_overlap=100):
    """
    A simple and robust sliding window chunking function.
    """
    # First, clean up whitespace and unnecessary newlines
    text = re.sub(r'\s+', ' ', text).strip()
    
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    # Use a step size to create overlapping chunks
    step = chunk_size - chunk_overlap
    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)
    
    return chunks

def build_faiss_index(chunks, model_name="all-MiniLM-L6-v2", save_path="embeddings/"):
    os.makedirs(save_path, exist_ok=True)
    model = SentenceTransformer(model_name)
    vectors = model.encode(chunks)

    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)

    faiss.write_index(index, os.path.join(save_path, "vector.index"))
    with open(os.path.join(save_path, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)

    print(f"✅ FAISS index built with {len(chunks)} chunks at {save_path}")


def preprocess(data_path, save_path):
    """
    Preprocesses a single file or directory using the simple chunker.
    """
    docs = load_documents(data_path)
    all_chunks = []

    for doc in docs:
        chunks = simple_chunk_text(doc)
        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError("No text was extracted from the documents. Please check your uploaded files.")

    build_faiss_index(all_chunks, save_path=save_path)
    return all_chunks