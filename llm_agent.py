import os
import json
import re
from gpt4all import GPT4All
from utils.preprocessing import simple_chunk_text

class LLMResponder:
    def __init__(self, model_path=r"D:\STUDY-ASSISTANT\models\Phi-3.1-mini-128k-instruct-F16.gguf"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ Model file not found at {model_path}")
        
        print(f"🔹 Loading GPT4All model from {model_path} ...")
        model_dir = os.path.dirname(model_path)
        model_filename = os.path.basename(model_path)
        self.model = GPT4All(model_name=model_filename, model_path=model_dir, allow_download=False)
        print("✅ Model loaded successfully!")

    def generate_answer(self, query, context_chunks, max_tokens=1024, top_k_chunks=5):
        context = "\n".join(context_chunks[:top_k_chunks])
        
        prompt = f"""<|user|>
You are a helpful study assistant. Answer the following question based ONLY on the provided context.
If the context is not sufficient, say so.

Context:
{context}

Question: {query}<|end|>
<|assistant|>
"""
        with self.model.chat_session():
            return self.model.generate(prompt, max_tokens=max_tokens, temp=0.3, top_k=40)

    def generate_summary(self, text_to_summarize: str, max_tokens=1024):
        """
        Generates a summary. If the text is small enough, it summarizes directly.
        If the text is too long, it uses the Map-Reduce technique.
        """
        # ⬇️ CORRECTED: This limit is now based on the model's ACTUAL context window of 2048 tokens.
        # 1 token is roughly 3-4 chars. Let's use 1800 tokens * 3.5 = 6300 chars as a safe limit.
        SAFE_CHARACTER_LIMIT = 6000

        # --- OPTIMIZATION: If the text fits, do a single-shot summary ---
        if len(text_to_summarize) < SAFE_CHARACTER_LIMIT:
            print("\n🧠 Document is small enough for a direct summary...")
            prompt = f"""<|user|>
Provide a clear and concise summary of the following study material. Focus on the key concepts, definitions, and main conclusions.

Study Material:
{text_to_summarize}<|end|>
<|assistant|>
"""
            with self.model.chat_session():
                return self.model.generate(prompt, max_tokens=max_tokens, temp=0.5)

        # --- FALLBACK: If text is too long, use Map-Reduce ---
        else:
            print(f"\n🧠 Document is too large. Starting Map-Reduce summary...")
            # Use a chunk size that's safe for the model's actual context limit
            # Set chunk size safely below the SAFE_CHARACTER_LIMIT
            chunks = simple_chunk_text(text_to_summarize, chunk_size=5000, chunk_overlap=200)
            chunk_summaries = []
            
            print(f"   -> Found {len(chunks)} chunks to summarize.")
            for i, chunk in enumerate(chunks):
                print(f"   -> Summarizing chunk {i + 1} of {len(chunks)}...")
                map_prompt = f"<|user|>\nSummarize this text, focusing on key points:\n\n{chunk}<|end|>\n<|assistant|>"
                with self.model.chat_session():
                    chunk_summary = self.model.generate(map_prompt, max_tokens=512, temp=0.3)
                chunk_summaries.append(chunk_summary)

            combined_summaries = "\n".join(chunk_summaries)
            
            # Check if the combined summaries also exceed the limit, if so, summarize them in batches too.
            # For simplicity, we'll assume the combined summaries will fit. A more robust solution might loop this process.
            if len(combined_summaries) < SAFE_CHARACTER_LIMIT:
                print("   -> Creating final summary...")
                reduce_prompt = f"""<|user|>
The following are several summaries of sequential parts of a larger document.
Combine them into a single, cohesive summary that captures the main ideas of the entire document.

Summaries:
{combined_summaries}<|end|>
<|assistant|>
"""
                with self.model.chat_session():
                    final_summary = self.model.generate(reduce_prompt, max_tokens=max_tokens, temp=0.5)
                return final_summary
            else:
                 # If combined summaries are still too long, we just return the combined text.
                 # A more advanced implementation could recursively summarize this text.
                print("   -> Combined summaries are too long for a final pass. Returning combined chunk summaries.")
                return combined_summaries