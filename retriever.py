import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ⬇️ UPDATED: Import the correct chunking function and the text extractor
from utils.preprocessing import simple_chunk_text
from quiz_generator.document_parser import extract_text

class Retriever:
    def __init__(self, embedding_model="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(embedding_model)
        self.index = None
        self.chunks = []
        self.document_texts = {}

    def build_index_for_student(self, student_folder):
        print(f"🔹 Building index for student folder: {student_folder}")
        
        all_chunks = []
        self.document_texts.clear()

        for filename in os.listdir(student_folder):
            if filename.lower().endswith((".pdf", ".txt")):
                file_path = os.path.join(student_folder, filename)
                
                try:
                    full_text = extract_text(file_path)
                    if not full_text or not full_text.strip():
                        print(f"⚠️ Warning: No text extracted from {filename}. Skipping.")
                        continue
                        
                    self.document_texts[filename] = full_text
                    
                    # ⬇️ UPDATED: Call the correct chunking function
                    chunks = simple_chunk_text(full_text)
                    all_chunks.extend(chunks)

                except Exception as e:
                    print(f"❌ Error processing {filename}: {e}")
        
        if not all_chunks:
            print("⚠️ Warning: No content to index. The assistant may not be able to answer questions.")
            return

        print("🔹 Creating embeddings...")
        embeddings = self.model.encode(all_chunks)
        embeddings = np.array(embeddings).astype("float32")

        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)

        self.index = index
        self.chunks = all_chunks

        print(f"✅ Built index with {len(all_chunks)} chunks from {len(self.document_texts)} documents.")

    def retrieve(self, query, top_k=5, score_threshold=0.6):
        if self.index is None or not self.chunks:
            print("⚠️ Warning: No index available for retrieval.")
            return []

        query_vec = self.model.encode([query])
        query_vec = np.array(query_vec).astype("float32")

        distances, indices = self.index.search(query_vec, top_k)

        results = []
        for i, dist in zip(indices[0], distances[0]):
            similarity_score = 1 - (dist / 4)

            if i < len(self.chunks) and similarity_score >= score_threshold:
                results.append((self.chunks[i], similarity_score))
        
        return results