# 🎓 Gemini EduRAG

> **Multimodal AI Learning Assistant powered by Retrieval-Augmented Generation (RAG)**

Gemini EduRAG is an AI-powered educational assistant that allows users to learn from their own educational content.

The system supports **PDF documents** and **YouTube videos**, processes their content, creates vector embeddings, stores the knowledge in **ChromaDB**, retrieves the most relevant information, and generates grounded answers using **Gemini with Groq fallback**.

It also includes an **Educational Podcast** feature that transforms retrieved learning material into an audio podcast using Gemini TTS.

---

## 🚀 Features

### 📄 PDF Learning

- Upload educational PDF documents.
- Extract text from PDFs.
- Split documents into overlapping chunks.
- Generate embeddings using Gemini.
- Store embeddings in ChromaDB.
- Retrieve relevant document chunks.
- Ask grounded questions about uploaded material.

### ▶️ YouTube Learning

- Process YouTube videos.
- Extract transcript content.
- Preserve timestamp information.
- Split transcripts into chunks.
- Generate embeddings.
- Store transcript knowledge in ChromaDB.
- Ask questions about video content.

### 🤖 AI Tutor

Gemini EduRAG uses Retrieval-Augmented Generation to answer questions based on the user's uploaded knowledge.

Instead of asking the LLM to answer only from its internal knowledge, the system first retrieves relevant information from the user's documents.

```text
User Question
      ↓
Query Embedding
      ↓
ChromaDB Retrieval
      ↓
Relevant Knowledge
      ↓
Gemini / Groq Generator
      ↓
Grounded Answer