# AI-based-Study-Assistant
A local AI-powered study assistant that converts PDFs and notes into searchable content using Retrieval-Augmented Generation (RAG), FAISS-based vector search, and a lightweight local LLM for grounded question answering and summarization.

🧠 The Problem
Large Language Models (LLMs) hallucinate when asked about private documents they haven't seen. Retraining an LLM on every new document is computationally expensive and impractical. This project solves that using RAG — giving the model relevant context at query time so it answers only from what's actually in the document.

System Architecture
<img width="662" height="517" alt="image" src="https://github.com/user-attachments/assets/590373e8-4a8a-449f-baca-29ccbf3d38fe" />




