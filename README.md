# 🤖 Agentic RAG — AI Agent with Tool Calling

An AI agent that searches documents, decides if it needs more information, makes multiple retrieval attempts, and explains its reasoning.

## 🚀 Live Demo

[agentic-rag.streamlit.app](https://agentic-rag.streamlit.app)

## 🧠 How the Agent Works

1. **Reads Question** — Agent receives user query
2. **Searches Documents** — Retrieves top chunks using embeddings
3. **Evaluates Confidence** — Checks if results are sufficient
4. **Refines if Needed** — Searches again with improved query
5. **Returns Answer** — Presents results with reasoning trace

## 🛠️ Tech Stack

- Python, Streamlit, Sentence Transformers, PyPDF2, NumPy

## ⚡ Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
