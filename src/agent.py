import os
from typing import List, Dict, Any
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from src.config import GOOGLE_API_KEY, OPENAI_API_KEY, GROQ_API_KEY

def get_llm(provider: str, api_key: str = None, model_name: str = None):
    """
    Instantiates the selected chat model provider.
    """
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        key = api_key or GOOGLE_API_KEY
        if not key:
            raise ValueError("Google/Gemini API Key is missing. Please set it in your environment or enter it in the sidebar.")
        return ChatGoogleGenerativeAI(
            model=model_name or "gemini-3.5-flash",
            google_api_key=key,
            temperature=0.2
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        key = api_key or OPENAI_API_KEY
        if not key:
            raise ValueError("OpenAI API Key is missing. Please set it in your environment or enter it in the sidebar.")
        return ChatOpenAI(
            model=model_name or "gpt-4o-mini",
            api_key=key,
            temperature=0.2
        )
    elif provider == "groq":
        from langchain_groq import ChatGroq
        key = api_key or GROQ_API_KEY
        if not key:
            raise ValueError("Groq API Key is missing. Please set it in your environment or enter it in the sidebar.")
        return ChatGroq(
            model=model_name or "llama-3.1-70b-versatile",
            groq_api_key=key,
            temperature=0.2
        )
    else:
        raise ValueError(f"Unsupported provider: {provider}")

def create_agent_executor(retriever, all_chunks: List[Any], provider: str = "google", api_key: str = None, model_name: str = None) -> AgentExecutor:
    """
    Constructs tools and builds the LangChain AgentExecutor dynamically for the uploaded PDF.
    """
    llm = get_llm(provider, api_key, model_name)
    
    # 1. Vector Search Tool
    @tool
    def query_vector_store(query: str) -> str:
        """Useful when you need to search the uploaded PDF for specific facts, details, or passages.
        Input should be a search query summarizing the user's question."""
        import streamlit as st
        # Retrieve relative documents
        docs = retriever.invoke(query)
        
        # Save retrieved docs to streamlit session state for Source Tracking UI
        try:
            if hasattr(st, "session_state"):
                st.session_state["retrieved_sources"] = docs
        except Exception:
            pass
            
        results = []
        for doc in docs:
            page = doc.metadata.get("display_page", "Unknown")
            content = doc.page_content.strip()
            results.append(f"[Source Page: {page}]\n{content}\n")
            
        return "\n---\n".join(results)

    # 2. Summarization Tool
    @tool
    def summarize_document(query: str = "") -> str:
        """Useful when the user asks to summarize the entire PDF document, list the main points, or describe its overall contents.
        No input parameter is strictly necessary, but can accept a query string."""
        # Large PDFs cannot be fully fit, so sample key sections: Start, Middle, End
        sample_chunks = all_chunks[:12]  # First ~10k chars
        if len(all_chunks) > 12:
            mid = len(all_chunks) // 2
            sample_chunks += all_chunks[mid:mid+4]  # Middle ~4k chars
            sample_chunks += all_chunks[-4:]        # End ~4k chars
            
        combined_text = "\n\n".join([
            f"[Page {c.metadata.get('display_page', '?')}]: {c.page_content}" 
            for c in sample_chunks
        ])
        
        prompt = (
            f"You are a professional research assistant. Please provide a clear, comprehensive summary of the "
            f"following text extracted from an uploaded document. Include the main themes, key findings, "
            f"and overall purpose of the document. Keep the summary structured and well-formatted with markdown and bullet points.\n\n"
            f"--- Document Content ---\n{combined_text}\n--- End Content ---"
        )
        
        response = llm.invoke(prompt)
        return response.content

    # Compile tools list
    tools = [query_vector_store, summarize_document]
    
    # 3. System prompt guiding the agent's behavior
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an intelligent, professional Agentic RAG assistant. "
                   "You have access to tools to search and summarize the uploaded PDF document.\n\n"
                   "Follow these rules:\n"
                   "1. If the user asks a general conversation starter or pleasantry (e.g. 'Hello', 'How are you?'), answer directly without using tools.\n"
                   "2. If you need to answer a question regarding the PDF content, always call 'query_vector_store'. Do not guess or answer from your general knowledge if the PDF contains the topic.\n"
                   "3. If the user asks for a summary of the document, call 'summarize_document'.\n"
                   "4. When answering using retrieved document information, always cite the source page numbers (e.g., [Page 3], [Page 12]) at the end of relevant statements.\n"
                   "5. If you cannot find the answer in the document search, explicitly state that you couldn't find the details in the PDF, but offer to provide general assistance if desired.\n"
                   "Be concise, professional, and clear in all responses."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    # Build tool calling agent
    agent = create_tool_calling_agent(llm, tools, prompt)
    
    # Create the runner
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        verbose=True, 
        handle_parsing_errors=True
    )
    
    return agent_executor
