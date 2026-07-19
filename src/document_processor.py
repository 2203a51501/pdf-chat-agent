import os
from pathlib import Path
from typing import List, Dict, Any, Tuple
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from src.config import EMBEDDINGS_MODEL_NAME, VECTOR_DB_DIR

# Initialize Hugging Face Embeddings globally (so it caches locally on first load)
# Uses all-MiniLM-L6-v2 which runs efficiently on CPU and low VRAM GPUs
_embeddings = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDINGS_MODEL_NAME,
            model_kwargs={'device': 'cpu'}  # Default to CPU to conserve VRAM for LLM
        )
    return _embeddings

def get_pdf_stats(file_path: str) -> Dict[str, Any]:
    """
    Parses a PDF file quickly and extracts basic statistics (file size, pages, char count).
    """
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    total_chars = sum(len(page.page_content) for page in pages)
    return {
        "page_count": len(pages),
        "total_characters": total_chars,
        "file_size_kb": round(os.path.getsize(file_path) / 1024, 2)
    }

def process_pdf(file_path: str, index_name: str) -> Tuple[FAISS, List[Dict[str, Any]]]:
    """
    Loads PDF, chunks it, embeds it using HuggingFaceEmbeddings, and saves FAISS index.
    Also returns document chunks for summary creation.
    """
    # 1. Load PDF
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    
    # 2. Split PDF text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(pages)
    
    # Ensure source metadata contains clean relative or base names
    for chunk in chunks:
        chunk.metadata["filename"] = Path(file_path).name
        # Page numbers are 0-indexed in PyPDFLoader, let's make them 1-indexed for display
        if "page" in chunk.metadata:
            chunk.metadata["display_page"] = chunk.metadata["page"] + 1
            
    # 3. Create semantic embeddings and save FAISS index
    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    save_path = VECTOR_DB_DIR / index_name
    vector_store.save_local(str(save_path))
    
    return vector_store, chunks

def load_vector_store(index_name: str) -> FAISS:
    """
    Loads a saved FAISS index from disk.
    """
    save_path = VECTOR_DB_DIR / index_name
    if not save_path.exists():
        raise FileNotFoundError(f"Vector database index '{index_name}' not found at {save_path}")
        
    embeddings = get_embeddings()
    return FAISS.load_local(
        str(save_path),
        embeddings,
        allow_dangerous_deserialization=True  # Required by LangChain to load pickle-serialized FAISS
    )
