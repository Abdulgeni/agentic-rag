<div align="center">

# 🤖 Agentic RAG Studio
### Autonomous Knowledge Agent with Self-Correcting Vector Retrieval & Gemini 2.5 Flash

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://agentic-rags.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![LLM Gemini 2.5 Flash](https://img.shields.io/badge/LLM-Gemini_2.5_Flash-orange.svg)](https://aistudio.google.com/)
[![Embeddings Free](https://img.shields.io/badge/Embeddings-Sentence_Transformers-green.svg)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

🚀 **[Try the Live App Here](https://agentic-rags.streamlit.app/)**

---

</div>

## 📌 Overview

**Agentic RAG Studio** is an enterprise-grade Retrieval-Augmented Generation system. Unlike traditional RAG applications that naively feed retrieved snippets into an LLM, **Agentic RAG Studio** operates as an **autonomous agent**:

1. **Evaluates Retrieval Quality:** Measures similarity scores of retrieved context against configured confidence thresholds.
2. **Self-Corrects & Re-Queries:** If initial context relevance is low, the agent engages **Gemini 2.5 Flash** to optimize and expand search query terms automatically.
3. **Synthesizes Answers with Citations:** Combines vector search results and streams responses live with exact document names and page numbers.

---

## ✨ Key Features

- 🧠 **Autonomous Query Optimization:** Dynamic query rewrite mechanism triggered when semantic similarity scores fall below threshold.
- ⚡ **Real-Time Streaming Responses:** Answers generated using `gemini-2.5-flash` with character-by-character live streaming via the official `google-genai` SDK.
- 📂 **In-Memory Page-Level PDF Parser:** Custom sliding-window chunking engine tracking metadata (`Doc Name`, `Page #`, `Chunk ID`).
- 🛠️ **Live Agent Execution Trace:** Real-time visibility into the agent's multi-step decision pipeline (`st.status`).
- 📊 **Knowledge Base Inspector:** Dedicated UI tab to preview chunk embeddings, document metadata, and similarity matrix analytics.
- 💰 **100% Free Local Embeddings:** Powered by `all-MiniLM-L6-v2` (`SentenceTransformers`) — zero embedding API costs.

---

## 🏗️ Agentic Execution Flow

```text
               ┌───────────────────────┐
               │    User Input Query   │
               └───────────┬───────────┘
                           │
                           ▼
          ┌─────────────────────────────────┐
          │ Step 1: Semantic Vector Search  │
          │  (SentenceTransformer Embedding)│
          └────────────────┬────────────────┘
                           │
            Max Similarity Score Evaluation
                           │
         ┌─────────────────┴─────────────────┐
         │                                   │
         ▼                                   ▼
 ┌───────────────┐                   ┌───────────────┐
 │ Score >= Min  │                   │  Score < Min  │
 │ (High Conf.)  │                   │  (Low Conf.)  │
 └───────┬───────┘                   └───────┬───────┘
         │                                   │
         │                         Agent Self-Correction
         │                        ┌──────────┴──────────┐
         │                        │ Query Optimization  │
         │                        │  Via Gemini Flash   │
         │                        └──────────┬──────────┘
         │                                   │
         │                        Re-Query & Deduplicate
         │                                   │
         └─────────────────┬─────────────────┘
                           │
                           ▼
          ┌─────────────────────────────────┐
          │ Step 3: Stream Answer Synthesis │
          │   (Gemini 2.5 Flash + Citations)│
          └─────────────────────────────────┘
