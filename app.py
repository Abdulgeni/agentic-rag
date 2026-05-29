import streamlit as st
import tempfile
import PyPDF2
import numpy as np
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Agentic RAG", page_icon="🤖")
st.title("🤖 Agentic RAG — AI Agent with Tool Calling")
st.markdown("An AI agent that searches documents, decides if it needs more info, and explains its reasoning.")

# Sidebar
with st.sidebar:
    st.header("🧠 How the Agent Works")
    st.markdown("""
    **Step 1:** Agent reads your question
    
    **Step 2:** Searches documents
    
    **Step 3:** Evaluates if results are sufficient
    
    **Step 4:** If not, searches again with refined query
    
    **Step 5:** Returns answer with reasoning
    
    ---
    🆓 100% Free — No API keys
    """)

# Load model
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# Upload files
uploaded_files = st.file_uploader(
    "Upload PDF documents:",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    all_chunks = []
    chunk_sources = []
    
    st.info(f"📂 Processing {len(uploaded_files)} documents...")
    
    for file_idx, uploaded_file in enumerate(uploaded_files):
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        
        pdf_reader = PyPDF2.PdfReader(tmp_path)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        
        doc_chunks = [chunk.strip() for chunk in text.split('\n\n') if len(chunk.strip()) > 100]
        
        for chunk in doc_chunks:
            all_chunks.append(chunk)
            chunk_sources.append({
                'doc_name': uploaded_file.name,
                'doc_index': file_idx
            })
        
        st.write(f"✅ {uploaded_file.name}: {len(doc_chunks)} chunks")
    
    st.success(f"📦 Total: {len(all_chunks)} chunks indexed")
    
    with st.spinner("🔢 Creating embeddings..."):
        chunk_embeddings = model.encode(all_chunks)
    
    # Agent search function
    def agent_search(query, top_k=3):
        """Agent tool: search documents and return results with confidence scores."""
        q_embedding = model.encode([query])[0]
        similarities = np.dot(chunk_embeddings, q_embedding) / (
            np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(q_embedding)
        )
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append({
                'chunk': all_chunks[idx][:500],
                'source': chunk_sources[idx]['doc_name'],
                'score': similarities[idx]
            })
        
        # Agent evaluates confidence
        avg_score = np.mean([r['score'] for r in results])
        confidence = "HIGH" if avg_score > 0.5 else "MEDIUM" if avg_score > 0.3 else "LOW"
        
        return results, confidence, avg_score
    
    # Main question
    question = st.text_input("Ask the agent a question:")
    
    if question:
        st.markdown("---")
        st.subheader("🤖 Agent Execution Trace")
        
        # Step 1: Initial search
        with st.spinner("🔍 Agent: Searching documents..."):
            results, confidence, avg_score = agent_search(question, top_k=3)
        
        st.markdown(f"**Step 1 — Initial Search**")
        st.markdown(f"Agent searched with original query: *'{question}'*")
        st.markdown(f"Confidence: **{confidence}** (avg score: {avg_score:.2f})")
        
        for i, r in enumerate(results):
            st.markdown(f"  📄 {r['source']} (score: {r['score']:.2f})")
        
        # Step 2: Agent decides if refinement needed
        if confidence == "LOW":
            st.markdown("---")
            st.markdown(f"**Step 2 — Agent Decision: Refining Search**")
            st.markdown(f"⚠️ Agent determined confidence is LOW. Refining query...")
            
            # Extract keywords for refined search
            keywords = question.split()[:5]  # Simple keyword extraction
            refined_query = " ".join(keywords) if keywords else question
            
            st.markdown(f"Agent refined query to: *'{refined_query}'*")
            
            with st.spinner("🔍 Agent: Re-searching with refined query..."):
                refined_results, refined_confidence, refined_score = agent_search(refined_query, top_k=5)
            
            st.markdown(f"Refined confidence: **{refined_confidence}** (avg score: {refined_score:.2f})")
            
            for i, r in enumerate(refined_results):
                st.markdown(f"  📄 {r['source']} (score: {r['score']:.2f})")
            
            final_results = refined_results
            final_confidence = refined_confidence
            st.markdown("**Agent Decision:** Used refined query results")
        else:
            final_results = results
            final_confidence = confidence
            st.markdown("**Agent Decision:** Initial results are sufficient")
        
        # Step 3: Present final answer
        st.markdown("---")
        st.subheader("📋 Agent Final Answer")
        
        st.markdown(f"**Confidence Level:** {final_confidence}")
        st.markdown(f"**Documents Searched:** {len(uploaded_files)}")
        st.markdown(f"**Chunks Retrieved:** {len(final_results)}")
        
        for rank, r in enumerate(final_results):
            with st.expander(f"Result #{rank+1} | 📄 {r['source']} | Score: {r['score']:.2f}"):
                st.write(r['chunk'])
        
        # Agent reasoning summary
        st.markdown("---")
        st.subheader("🧠 Agent Reasoning Summary")
        st.markdown(f"""
        - **Initial Query:** {question}
        - **Search Strategy:** {'Refined search needed' if confidence == 'LOW' else 'Single search sufficient'}
        - **Final Confidence:** {final_confidence}
        - **Sources Used:** {len(set(r['source'] for r in final_results))} documents
        """)