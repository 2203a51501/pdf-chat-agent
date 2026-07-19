# Agentic RAG: Chat with your PDF 🤖📄

A production-grade, hardware-optimized **Retrieval-Augmented Generation (RAG)** application built with **Streamlit** and **LangChain**. Instead of using a standard sequential retrieval chain, this application implements an **Agentic Router** that dynamically selects the best tool based on user intent (Vector Search, Smart Summarization, or General Chat).

This project is designed for portfolios and resumes to showcase modern LLM engineering patterns, hybrid compute design, and clean modular code.

---

## Key Features

1.  **Multi-Tool Agentic Router (LangChain AgentExecutor)**: Evaluates user prompts and routes execution dynamically:
    *   *Vector Search Tool:* Query specific facts or details from the PDF.
    *   *Summarization Tool:* Generates a high-level summary of the PDF by sampling page ranges (accommodating large PDFs).
    *   *General Chat:* Handles pleasantries and conversational prompts directly without querying the vector database, saving API cost and execution speed.
2.  **Hybrid Compute Architecture (VRAM-optimized)**:
    *   *Embeddings:* Generates semantic indexes locally using HuggingFace's lightweight `all-MiniLM-L6-v2` model.
    *   *LLM:* Routes generative output to high-performance cloud APIs (Google Gemini, OpenAI, or Groq) to fit within standard consumer GPU memory constraints.
3.  **Local Vector Store Caching**: Uses `FAISS` for fast, CPU-efficient, local similarity search and persistence on disk.
4.  **Source Tracking & Citations**: Explicitly isolates and displays the specific snippets and pages from the PDF document used by the agent to construct its answers.
5.  **Conversational Memory**: Retains memory across dialogue turns for contextual follow-ups.

---

## Technical Architecture

```mermaid
graph TD
    User([User Input]) --> Agent[Agentic Router - LangChain]
    Agent -->|Evaluate Intent| Decision{Which Tool?}
    Decision -->|Specific Fact/Details| ToolA[Vector Search Tool]
    Decision -->|Full Document Summary| ToolB[Summarization Tool]
    Decision -->|Pleasantries/General Qs| ToolC[Direct Chat Response]
    
    ToolA --> FAISS[(Local FAISS Vector DB)]
    FAISS --> LocalEmbed[Local Embedding: all-MiniLM-L6-v2]
    
    ToolB --> MapReduce[Smart Sample Synthesizer]
    
    ToolA & ToolB & ToolC --> LLM[Cloud LLM: Gemini / OpenAI / Groq]
    LLM --> UI[Streamlit UI - Chat & Sources]
```

---

## Installation & Setup

### 1. Clone the Repository
Open a terminal in the folder containing these files:
```bash
cd pdf_chat_agent
```

### 2. Create and Activate a Virtual Environment
**On Windows:**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Setup Environment Variables
Copy `.env.example` to a new file named `.env`:
```bash
copy .env.example .env
```
Open `.env` in a text editor and fill in your API key (e.g. `GEMINI_API_KEY` from Google AI Studio).

---

## Running the Application

Launch the Streamlit web server:
```bash
streamlit run app.py
```

The web application should load automatically in your browser (usually at `http://localhost:8501`).

---

## Testing & Scenarios to Try

1.  **Direct Pleasantry:**
    *   *Input:* "Hi, who are you?"
    *   *Expected behavior:* The agent replies immediately without invoking tools.
2.  **Specific Query (Vector Search):**
    *   *Input:* "What is the main finding in section 3?" (Ensure a PDF has been uploaded first).
    *   *Expected behavior:* The agent calls the `query_vector_store` tool and prints citations. You will see a collapsible "Citations & Context Sources" section detailing the pages used.
3.  **Document Summary (Summarization):**
    *   *Input:* "Summarize the entire PDF document for me."
    *   *Expected behavior:* The agent calls `summarize_document` and presents a comprehensive overview.
