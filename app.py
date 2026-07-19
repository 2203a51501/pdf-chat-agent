import os
import streamlit as st
from pathlib import Path
from langchain_core.messages import HumanMessage, AIMessage

from src.config import (
    DEFAULT_PROVIDER,
    GOOGLE_API_KEY,
    OPENAI_API_KEY,
    GROQ_API_KEY,
    DATA_DIR
)
from src.document_processor import process_pdf, get_pdf_stats
from src.agent import create_agent_executor

# --- PAGE SETUP ---
st.set_page_config(
    page_title="PDF Agent - Advanced RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- PREMIUM CUSTOM STYLING ---
st.markdown("""
<style>
    /* Google Fonts Import */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

    /* Variables and Core Theme overrides */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, h4 {
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        letter-spacing: -0.02em;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Glassmorphism card for details */
    .stats-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 1.5rem;
        margin-bottom: 1rem;
        border-radius: 12px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
    }
    
    /* Sleek gradient text for headings */
    .gradient-text {
        background: linear-gradient(135deg, #FF8a00, #E52E71, #6200EE);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: inline-block;
        font-weight: 700;
    }
    
    .tech-pill {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        background: rgba(98, 0, 238, 0.15);
        color: #b794f4;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.5rem;
        border: 1px solid rgba(98, 0, 238, 0.3);
    }
    
    /* Custom chat styles */
    .stChatMessage {
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    
    /* Animation effects */
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }
    .pulse-effect {
        animation: pulse 2s infinite ease-in-out;
    }
</style>
""", unsafe_allow_html=True)

# --- SESSION STATE INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "agent_executor" not in st.session_state:
    st.session_state.agent_executor = None
if "retrieved_sources" not in st.session_state:
    st.session_state.retrieved_sources = []
if "pdf_stats" not in st.session_state:
    st.session_state.pdf_stats = None
if "current_file" not in st.session_state:
    st.session_state.current_file = None

# --- SIDEBAR: SETTINGS & UPLOAD ---
with st.sidebar:
    st.markdown('<h2 style="margin-top:0;">🤖 Settings & API Keys</h2>', unsafe_allow_html=True)
    
    # 1. Select Model Provider
    provider = st.selectbox(
        "LLM Provider",
        options=["google", "openai", "groq"],
        index=["google", "openai", "groq"].index(DEFAULT_PROVIDER)
    )
    
    # 2. API Key Entry
    api_key = ""
    if provider == "google":
        api_key = st.text_input("Gemini API Key", value=GOOGLE_API_KEY or "", type="password", 
                               help="Obtain from Google AI Studio. Uses environment key if available.")
    elif provider == "openai":
        api_key = st.text_input("OpenAI API Key", value=OPENAI_API_KEY or "", type="password",
                               help="Uses environment key if available.")
    elif provider == "groq":
        api_key = st.text_input("Groq API Key", value=GROQ_API_KEY or "", type="password",
                               help="Uses environment key if available.")
        
    # Model Selection dropdown based on provider
    model_name = None
    if provider == "google":
        model_name = st.selectbox("Model", ["gemini-3.5-flash", "gemini-3.5-pro", "gemini-2.5-flash"], index=0)
    elif provider == "openai":
        model_name = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], index=0)
    elif provider == "groq":
        model_name = st.selectbox("Model", ["llama-3.1-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"], index=0)

    st.markdown("---")
    st.markdown('<h3>📄 Upload Document</h3>', unsafe_allow_html=True)
    
    # 3. PDF Upload Widget
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    
    if uploaded_file is not None:
        # Check if it's a new file
        if st.session_state.current_file != uploaded_file.name:
            st.session_state.pdf_processed = False
            st.session_state.agent_executor = None
            st.session_state.pdf_stats = None
            st.session_state.messages = []
            st.session_state.current_file = uploaded_file.name
            
        if not st.session_state.pdf_processed:
            with st.status("🧠 Processing PDF and building index...", expanded=True) as status:
                try:
                    # Save file locally
                    temp_path = DATA_DIR / uploaded_file.name
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    status.write("Parsing document structure...")
                    stats = get_pdf_stats(str(temp_path))
                    st.session_state.pdf_stats = stats
                    
                    status.write("Chunking text & generating local sentence embeddings (all-MiniLM-L6-v2)...")
                    index_name = f"faiss_index_{Path(uploaded_file.name).stem}"
                    vector_store, all_chunks = process_pdf(str(temp_path), index_name)
                    
                    status.write("Initializing Agentic tools...")
                    # Initialize agent executor
                    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
                    agent_executor = create_agent_executor(
                        retriever=retriever,
                        all_chunks=all_chunks,
                        provider=provider,
                        api_key=api_key if api_key else None,
                        model_name=model_name
                    )
                    
                    st.session_state.agent_executor = agent_executor
                    st.session_state.pdf_processed = True
                    status.update(label="✅ Uploaded and processed successfully!", state="complete", expanded=False)
                except Exception as e:
                    status.update(label=f"❌ Error: {str(e)}", state="error")
                    st.error(f"Failed to process PDF: {e}")
                    
    # Display PDF Stats if processed
    if st.session_state.pdf_processed and st.session_state.pdf_stats:
        stats = st.session_state.pdf_stats
        st.markdown(f"""
        <div class="stats-card">
            <h4 style="margin-top:0; color:#5c7cfa;">📊 Document Stats</h4>
            <table style="width:100%; border-collapse: collapse; font-size:0.85rem;">
                <tr><td style="padding:4px 0; color:#a5b4fc;">File Size:</td><td style="text-align:right; font-weight:600;">{stats['file_size_kb']} KB</td></tr>
                <tr><td style="padding:4px 0; color:#a5b4fc;">Total Pages:</td><td style="text-align:right; font-weight:600;">{stats['page_count']}</td></tr>
                <tr><td style="padding:4px 0; color:#a5b4fc;">Characters:</td><td style="text-align:right; font-weight:600;">{stats['total_characters']:,}</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    # 4. Clear Conversation Button
    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- MAIN APP LAYOUT ---
# Header Section
st.markdown("""
<div style="text-align: center; margin-bottom: 2rem;">
    <h1 style="font-size: 2.75rem; margin-bottom: 0.5rem;">
        <span class="gradient-text">Chat with your PDF</span> ⚡ Agentic RAG
    </h1>
    <p style="font-size: 1.1rem; color: #a5b4fc; max-width: 650px; margin: 0 auto;">
        An intelligent RAG system utilizing local embeddings and dynamic tool routing to search, summarize, and talk with your documents.
    </p>
</div>
""", unsafe_allow_html=True)

# Technical stack badges
st.markdown("""
<div style="text-align: center; margin-bottom: 2rem;">
    <span class="tech-pill">LangChain Agent</span>
    <span class="tech-pill">all-MiniLM-L6-v2 Embeddings</span>
    <span class="tech-pill">FAISS Index</span>
    <span class="tech-pill">Streamlit Frontend</span>
</div>
""", unsafe_allow_html=True)

# If no PDF uploaded, display instruction dashboard
if not st.session_state.pdf_processed:
    cols = st.columns([1, 6, 1])
    with cols[1]:
        st.markdown("""
        <div class="stats-card" style="text-align: center; padding: 2.5rem;">
            <h3 style="color:#a5b4fc; margin-top:0;">👋 Welcome! Let's get started.</h3>
            <p style="color:#94a3b8; font-size:1rem; line-height:1.6;">
                This system runs a fully agentic loop. When you ask a question, the agent evaluates the intent:
            </p>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-top: 1.5rem; text-align: left;">
                <div style="padding:1rem; background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.05); border-radius:8px;">
                    <strong style="color:#5c7cfa;">💬 Conversational Chat</strong><br>
                    Handles general chat, greetings, and context-free questions without searching the vector base.
                </div>
                <div style="padding:1rem; background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.05); border-radius:8px;">
                    <strong style="color:#0ea5e9;">🔍 Vector Search</strong><br>
                    Extracts specific details, figures, and definitions from PDF pages using semantic similarity.
                </div>
                <div style="padding:1rem; background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.05); border-radius:8px;">
                    <strong style="color:#10b981;">📝 Smart Summary</strong><br>
                    Synthesizes multiple pages and sections to draft a high-level review of the PDF's content.
                </div>
            </div>
            <div style="margin-top:2rem; padding: 1rem; border-radius:8px; border: 1px dashed #6200EE; display: inline-block;" class="pulse-effect">
                <span style="font-weight:600; color:#b794f4;">👈 Upload a PDF document in the sidebar to start chatting!</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
else:
    # --- CHAT INTERFACE ---
    # Display previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # Display sources if present
            if msg["role"] == "assistant" and "sources" in msg and msg["sources"]:
                with st.expander("🔍 Citations & Context Sources"):
                    for idx, doc in enumerate(msg["sources"]):
                        page = doc.metadata.get("display_page", "Unknown")
                        filename = doc.metadata.get("filename", "Document")
                        st.markdown(f"**Source {idx+1}: {filename} (Page {page})**")
                        st.caption(doc.page_content)
                        st.markdown("---")

    # Chat Input
    if user_query := st.chat_input("Ask a question about the PDF..."):
        # 1. Display user query
        with st.chat_message("user"):
            st.markdown(user_query)
        st.session_state.messages.append({"role": "user", "content": user_query})
        
        # 2. Call Agent Executor
        with st.chat_message("assistant"):
            st.session_state["retrieved_sources"] = []  # Clear previous run sources
            response_container = st.empty()
            
            with st.spinner("🤖 Thinking..."):
                try:
                    # Convert history to LangChain format
                    chat_history = []
                    # Pass the last 8 messages for windowed memory context
                    for msg in st.session_state.messages[-9:-1]:
                        if msg["role"] == "user":
                            chat_history.append(HumanMessage(content=msg["content"]))
                        else:
                            chat_history.append(AIMessage(content=msg["content"]))
                            
                    # Trigger agent execution
                    result = st.session_state.agent_executor.invoke({
                        "input": user_query,
                        "chat_history": chat_history
                    })
                    
                    output_text = result["output"]
                    response_container.markdown(output_text)
                    
                    # Track any retrieved sources
                    sources = st.session_state.get("retrieved_sources", [])
                    
                    # Display sources in container
                    if sources:
                        with st.expander("🔍 Citations & Context Sources"):
                            for idx, doc in enumerate(sources):
                                page = doc.metadata.get("display_page", "Unknown")
                                filename = doc.metadata.get("filename", "Document")
                                st.markdown(f"**Source {idx+1}: {filename} (Page {page})**")
                                st.caption(doc.page_content)
                                st.markdown("---")
                                
                    # Append message to list
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": output_text,
                        "sources": sources
                    })
                    
                except Exception as e:
                    error_msg = f"Sorry, I encountered an error executing the agent: {str(e)}"
                    response_container.markdown(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
                    st.error(f"Execution Error: {e}")
