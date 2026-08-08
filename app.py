import io
import re
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types

# Try importing pypdf, fallback to PyPDF2
try:
    import pypdf as pdf_loader
except ImportError:
    import PyPDF2 as pdf_loader


# ==========================================
# PAGE CONFIGURATION & CUSTOM STYLING
# ==========================================
st.set_page_config(
    page_title="Agentic RAG Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished UI
st.markdown("""
<style>
    .main .block-container { padding-top: 2rem; }
    .stAlert { border-radius: 10px; }
    .source-box {
        background-color: #f8f9fa;
        border-left: 4px solid #4A90E2;
        padding: 10px;
        border-radius: 4px;
        margin-bottom: 8px;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 12px;
        border-radius: 8px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# CACHED RESOURCE LOADING
# ==========================================
@st.cache_resource(show_spinner="Loading Embedding Model...")
def load_embedding_model():
    """Loads lightweight free SentenceTransformer model."""
    return SentenceTransformer('all-MiniLM-L6-v2')

embedding_model = load_embedding_model()


# ==========================================
# HELPER FUNCTIONS & CHUNKER
# ==========================================
def recursive_chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Splits text into overlapping chunks for better semantic coverage."""
    text = re.sub(r'\s+', ' ', text).strip()
    if not text:
        return []
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if len(chunk) > 30:  # Ignore trivial snippets
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def extract_pdf_data(uploaded_file, chunk_size=500, overlap=100):
    """Parses uploaded PDF bytes and returns chunks with page metadata."""
    chunks = []
    metadata = []
    
    file_bytes = io.BytesIO(uploaded_file.read())
    reader = pdf_loader.PdfReader(file_bytes)
    
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        page_chunks = recursive_chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        
        for idx, chunk in enumerate(page_chunks):
            chunks.append(chunk)
            metadata.append({
                "doc_name": uploaded_file.name,
                "page": page_num,
                "chunk_id": f"{uploaded_file.name}_p{page_num}_c{idx}"
            })
            
    return chunks, metadata

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Computes cosine similarity between array of vector embeddings and query vector."""
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-10)
    b_norm = b / (np.linalg.norm(b) + 1e-10)
    return np.dot(a_norm, b_norm)


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "knowledge_base" not in st.session_state:
    st.session_state.knowledge_base = {
        "chunks": [],
        "metadata": [],
        "embeddings": None
    }


# ==========================================
# SIDEBAR CONTROLS
# ==========================================
with st.sidebar:
    st.title("⚙️ Agent Settings")
    
    gemini_api_key = st.text_input(
        "Gemini API Key:",
        type="password",
        help="Needed for Agent Reasoning & Answer Synthesis."
    )
    if not gemini_api_key:
        st.info("💡 Get a free API key at [Google AI Studio](https://aistudio.google.com/apikey)")
    
    st.divider()
    
    st.subheader("⚙️ Indexing Options")
    chunk_size = st.slider("Chunk Size (chars)", 300, 1000, 500, step=50)
    chunk_overlap = st.slider("Chunk Overlap (chars)", 50, 300, 100, step=25)
    confidence_threshold = st.slider("Min Confidence Score Threshold", 0.2, 0.7, 0.4, step=0.05)
    
    st.divider()
    
    if st.button("🗑️ Clear Chat & Knowledge Base", use_container_width=True):
        st.session_state.messages = []
        st.session_state.knowledge_base = {"chunks": [], "metadata": [], "embeddings": None}
        st.rerun()


# ==========================================
# MAIN INTERFACE & TAB LAYOUT
# ==========================================
st.title("🤖 Agentic RAG Studio")
st.caption("Autonomous document agent powered by Sentence Transformers & Gemini 2.5 Flash")

tab_chat, tab_kb = st.tabs(["💬 Chat Assistant", "📚 Knowledge Base Inspector"])


# ==========================================
# TAB 2: KNOWLEDGE BASE INDEXING & VIEW
# ==========================================
with tab_kb:
    st.subheader("📂 Document Management")
    uploaded_files = st.file_uploader(
        "Upload PDF Documents:",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("🚀 Process & Embed Documents", type="primary"):
            all_chunks = []
            all_metadata = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for idx, file in enumerate(uploaded_files):
                status_text.text(f"Processing {file.name}...")
                chunks, meta = extract_pdf_data(file, chunk_size, chunk_overlap)
                all_chunks.extend(chunks)
                all_metadata.extend(meta)
                progress_bar.progress((idx + 1) / len(uploaded_files))
            
            if all_chunks:
                status_text.text("Creating vector embeddings...")
                embeddings = embedding_model.encode(all_chunks, show_progress_bar=False)
                
                st.session_state.knowledge_base = {
                    "chunks": all_chunks,
                    "metadata": all_metadata,
                    "embeddings": embeddings
                }
                st.success(f"Successfully indexed {len(all_chunks)} text chunks across {len(uploaded_files)} document(s)!")
            else:
                st.error("No valid text could be extracted from the uploaded PDF(s).")

    kb = st.session_state.knowledge_base
    if kb["chunks"]:
        st.divider()
        col1, col2 = st.columns(2)
        col1.metric("Indexed Chunks", len(kb["chunks"]))
        col2.metric("Embedding Dimension", kb["embeddings"].shape[1] if kb["embeddings"] is not None else 0)
        
        with st.expander("🔍 Preview Chunks"):
            for i, (c, m) in enumerate(zip(kb["chunks"][:20], kb["metadata"][:20])):
                st.markdown(f"**Chunk #{i+1}** | `Doc: {m['doc_name']}` | `Page: {m['page']}`")
                st.text(c)
                st.divider()
    else:
        st.info("Upload PDF files above to populate the agent's knowledge base.")


# ==========================================
# AGENT RAG CORE LOGIC
# ==========================================
def agent_vector_search(query: str, top_k: int = 4):
    """Executes vector search against session knowledge base."""
    kb = st.session_state.knowledge_base
    if not kb["chunks"] or kb["embeddings"] is None:
        return [], 0.0, "LOW"
    
    q_emb = embedding_model.encode([query])[0]
    scores = cosine_similarity(kb["embeddings"], q_emb)
    
    top_indices = np.argsort(scores)[-top_k:][::-1]
    
    results = []
    for idx in top_indices:
        results.append({
            "chunk": kb["chunks"][idx],
            "metadata": kb["metadata"][idx],
            "score": float(scores[idx])
        })
    
    max_score = float(np.max(scores)) if len(scores) > 0 else 0.0
    confidence = "HIGH" if max_score >= confidence_threshold else "LOW"
    
    return results, max_score, confidence


def agent_refine_query(original_query: str, api_key: str) -> str:
    """Agent tool: Uses Gemini to rewrite query into better retrieval keywords."""
    try:
        client = genai.Client(api_key=api_key)
        prompt = f"""You are a search optimization agent. Rephrase the user question into an explicit, search-optimized query targeting core keywords and semantic terms. Return ONLY the optimized search string.

User Question: {original_query}
Optimized Search Query:"""
        
        resp = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt
        )
        return resp.text.strip() if resp.text else original_query
    except Exception:
        return original_query


# ==========================================
# TAB 1: INTERACTIVE CHAT & AGENT TRACE
# ==========================================
with tab_chat:
    # Display message history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("📄 Viewed Sources & Citations"):
                    for src in msg["sources"]:
                        st.markdown(f"- **{src['metadata']['doc_name']}** (Page {src['metadata']['page']}) — *Relevance: {src['score']:.2f}*")
                        st.caption(src["chunk"])

    # Handle User Input
    if user_query := st.chat_input("Ask a question about your documents..."):
        # Check Knowledge Base
        kb = st.session_state.knowledge_base
        if not kb["chunks"]:
            st.warning("⚠️ Please upload and process PDF documents in the 'Knowledge Base Inspector' tab first!")
            st.stop()

        # Add User Message to History
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Assistant Execution Block
        with st.chat_message("assistant"):
            final_sources = []
            
            # Live Execution Trace Container
            with st.status("🤖 Agent actively processing query...", expanded=True) as status:
                
                # Step 1: Initial Retrieval
                status.write("🔍 **Step 1:** Executing semantic vector search...")
                results, max_score, confidence = agent_vector_search(user_query, top_k=4)
                status.write(f"📊 Initial max similarity score: `{max_score:.3f}` | Confidence: **{confidence}**")
                
                final_sources = results
                
                # Step 2: Agent Decision & Query Optimization (If Confidence is Low)
                if confidence == "LOW" and gemini_api_key:
                    status.write("⚠️ **Step 2:** Low retrieval confidence detected. Agent initiating Query Optimization...")
                    
                    refined_query = agent_refine_query(user_query, gemini_api_key)
                    status.write(f"🧠 Agent refined query to: *'{refined_query}'*")
                    
                    refined_results, ref_max_score, _ = agent_vector_search(refined_query, top_k=4)
                    status.write(f"📊 Refined search max similarity score: `{ref_max_score:.3f}`")
                    
                    # Deduplicate sources based on chunk content
                    seen = {r["chunk"]: r for r in results}
                    for r in refined_results:
                        seen[r["chunk"]] = r
                    final_sources = list(seen.values())[:5]
                    
                else:
                    status.write("✅ **Step 2:** Initial retrieved context is sufficient.")
                
                status.write("✍️ **Step 3:** Synthesizing structured response...")
                status.update(label="✅ Agent processing complete!", state="complete", expanded=False)

            # Build Context String for Gemini Synthesis
            context_blocks = []
            for i, src in enumerate(final_sources, start=1):
                context_blocks.append(
                    f"[Source {i} - {src['metadata']['doc_name']} Page {src['metadata']['page']}]\n{src['chunk']}"
                )
            formatted_context = "\n\n".join(context_blocks)

            # Step 3: Synthesis Generation
            if gemini_api_key:
                try:
                    client = genai.Client(api_key=gemini_api_key)
                    
                    system_prompt = """You are an expert AI Assistant. Answer the user's question precisely using ONLY the provided document context.
- Cite your sources directly in the text using bracketed references like [Source 1] or [Source 2].
- If the answer is not contained in the context, explicitly state: "I could not find sufficient information in the provided documents to answer your question."
- Keep your formatting clear and structured using Markdown.
"""
                    full_prompt = f"{system_prompt}\n\nContext:\n{formatted_context}\n\nUser Question: {user_query}\n\nAnswer:"

                    # Stream Response
                    response_placeholder = st.empty()
                    full_response = ""
                    
                    stream = client.models.generate_content_stream(
                        model='gemini-2.5-flash',
                        contents=full_prompt
                    )
                    
                    for chunk in stream:
                        if chunk.text:
                            full_response += chunk.text
                            response_placeholder.markdown(full_response + "▌")
                    
                    response_placeholder.markdown(full_response)
                    
                    # Display Citation Expander
                    if final_sources:
                        with st.expander("📄 Viewed Sources & Citations"):
                            for src in final_sources:
                                st.markdown(f"- **{src['metadata']['doc_name']}** (Page {src['metadata']['page']}) — *Relevance: {src['score']:.2f}*")
                                st.caption(src["chunk"])
                    
                    # Save Assistant Message
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_response,
                        "sources": final_sources
                    })

                except Exception as e:
                    st.error(f"Error communicating with Gemini API: {e}")
            else:
                # Fallback if no API Key provided
                fallback_text = "⚠️ **Gemini API key missing.** Showing retrieved document chunks below:"
                st.markdown(fallback_text)
                with st.expander("📄 Retrieved Context Chunks"):
                    for src in final_sources:
                        st.markdown(f"- **{src['metadata']['doc_name']}** (Page {src['metadata']['page']}) — *Relevance: {src['score']:.2f}*")
                        st.caption(src["chunk"])
                        
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": fallback_text,
                    "sources": final_sources
                })