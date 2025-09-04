"""Streamlit frontend for the document search and RAG system."""

import streamlit as st
import requests
import json
from typing import List, Dict, Any, Optional
import pandas as pd
from datetime import datetime, timedelta
import os
from pathlib import Path

# Configure page
st.set_page_config(
    page_title="Document Search & AI Assistant",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration
API_BASE_URL = "http://localhost:8001"
SUPPORTED_EXTENSIONS = ['.pdf', '.docx', '.xlsx', '.csv', '.txt', '.png', '.jpg', '.jpeg']

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .search-result {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    .source-citation {
        background-color: #e3f2fd;
        padding: 0.5rem;
        border-radius: 0.3rem;
        margin: 0.3rem 0;
        font-size: 0.9rem;
    }
    .chat-message {
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0.5rem;
    }
    .user-message {
        background-color: #e3f2fd;
        text-align: right;
    }
    .assistant-message {
        background-color: #f1f8e9;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

def check_api_connection() -> bool:
    """Check if the API server is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/", timeout=5)
        return response.status_code == 200
    except:
        return False

def get_system_status() -> Optional[Dict[str, Any]]:
    """Get system status from API."""
    try:
        response = requests.get(f"{API_BASE_URL}/status", timeout=10)
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return None

def upload_document(file) -> Dict[str, Any]:
    """Upload a document to the API."""
    try:
        files = {"file": (file.name, file, file.type)}
        response = requests.post(f"{API_BASE_URL}/upload", files=files, timeout=60)
        return response.json()
    except Exception as e:
        return {"success": False, "message": f"Upload failed: {str(e)}"}

def search_documents(query: str, search_type: str = "hybrid", max_results: int = 20) -> Dict[str, Any]:
    """Search documents using the API."""
    try:
        payload = {
            "query": query,
            "search_type": search_type,
            "max_results": max_results
        }
        response = requests.post(f"{API_BASE_URL}/search", json=payload, timeout=30)
        return response.json()
    except Exception as e:
        return {"results": [], "total_results": 0, "error": str(e)}

def chat_with_documents(message: str, conversation_id: Optional[str] = None) -> Dict[str, Any]:
    """Chat with documents using RAG."""
    try:
        payload = {
            "message": message,
            "conversation_id": conversation_id
        }
        response = requests.post(f"{API_BASE_URL}/chat", json=payload, timeout=60)
        return response.json()
    except Exception as e:
        return {"response": f"Chat failed: {str(e)}", "sources": [], "conversation_id": None}

def get_documents() -> List[Dict[str, Any]]:
    """Get list of uploaded documents."""
    try:
        response = requests.get(f"{API_BASE_URL}/documents", timeout=10)
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return []

def delete_document(doc_id: int) -> bool:
    """Delete a document."""
    try:
        response = requests.delete(f"{API_BASE_URL}/documents/{doc_id}", timeout=10)
        return response.status_code == 200
    except:
        return False

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🔍 Document Search & AI Assistant</h1>', unsafe_allow_html=True)
    st.markdown("**Privacy-first document search with AI-powered chat capabilities**")
    
    # Check API connection
    if not check_api_connection():
        st.error("⚠️ Cannot connect to the backend API. Please ensure the server is running on http://localhost:8000")
        st.info("To start the server, run: `cd backend && python main.py`")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("📊 System Status")
        
        # Get system status
        status = get_system_status()
        if status:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Documents", status.get("total_documents", 0))
            with col2:
                st.metric("Chunks", status.get("total_chunks", 0))
            
            embedding_stats = status.get("embedding_stats", {})
            if embedding_stats:
                st.metric("Vectors", embedding_stats.get("total_vectors", 0))
        
        st.divider()
        
        # Navigation
        st.header("🧭 Navigation")
        tab_selection = st.radio(
            "Choose a feature:",
            ["📤 Upload Documents", "🔍 Search Documents", "💬 AI Chat", "📋 Document Library"],
            label_visibility="collapsed"
        )
    
    # Main content area
    if tab_selection == "📤 Upload Documents":
        upload_tab()
    elif tab_selection == "🔍 Search Documents":
        search_tab()
    elif tab_selection == "💬 AI Chat":
        chat_tab()
    elif tab_selection == "📋 Document Library":
        library_tab()

def upload_tab():
    """Document upload interface."""
    st.header("📤 Upload Documents")
    st.markdown("Upload your documents to make them searchable. Supported formats: PDF, Word, Excel, CSV, Text, Images")
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        accept_multiple_files=True,
        type=['pdf', 'docx', 'xlsx', 'csv', 'txt', 'png', 'jpg', 'jpeg'],
        help="You can upload multiple files at once"
    )
    
    if uploaded_files:
        st.subheader(f"📁 Selected Files ({len(uploaded_files)})")
        
        # Show file details
        for file in uploaded_files:
            with st.expander(f"📄 {file.name} ({file.size:,} bytes)"):
                st.write(f"**Type:** {file.type}")
                st.write(f"**Size:** {file.size:,} bytes")
        
        # Upload button
        if st.button("🚀 Upload All Files", type="primary", use_container_width=True):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            results = []
            for i, file in enumerate(uploaded_files):
                status_text.text(f"Processing {file.name}...")
                progress_bar.progress((i + 1) / len(uploaded_files))
                
                result = upload_document(file)
                results.append((file.name, result))
            
            status_text.empty()
            progress_bar.empty()
            
            # Show results
            st.subheader("📊 Upload Results")
            
            successful_uploads = 0
            for filename, result in results:
                if result.get("success"):
                    successful_uploads += 1
                    st.success(f"✅ {filename}: {result.get('chunks_created', 0)} chunks created")
                else:
                    st.error(f"❌ {filename}: {result.get('message', 'Unknown error')}")
            
            if successful_uploads > 0:
                st.balloons()
                st.info(f"🎉 Successfully uploaded {successful_uploads} out of {len(uploaded_files)} files!")

def search_tab():
    """Document search interface."""
    st.header("🔍 Search Documents")
    st.markdown("Search through your uploaded documents using keyword, semantic, or hybrid search")
    
    # Search configuration
    col1, col2, col3 = st.columns([3, 1, 1])
    
    with col1:
        query = st.text_input(
            "Search query",
            placeholder="Enter your search query...",
            help="Try natural language queries like 'financial reports from 2023' or specific keywords"
        )
    
    with col2:
        search_type = st.selectbox(
            "Search type",
            ["hybrid", "keyword", "semantic"],
            help="Hybrid combines keyword and semantic search for best results"
        )
    
    with col3:
        max_results = st.number_input(
            "Max results",
            min_value=5,
            max_value=50,
            value=20,
            step=5
        )
    
    # Search button
    if st.button("🔍 Search", type="primary", use_container_width=True) and query:
        with st.spinner("Searching documents..."):
            results = search_documents(query, search_type, max_results)
        
        if "error" in results:
            st.error(f"Search failed: {results['error']}")
            return
        
        # Display results
        st.subheader(f"📋 Search Results ({results['total_results']} found)")
        
        if results['total_results'] == 0:
            st.info("No results found. Try different keywords or upload more documents.")
            return
        
        # Results display
        for i, result in enumerate(results['results']):
            with st.container():
                st.markdown(f"""
                <div class="search-result">
                    <h4>📄 {result['title']} (Score: {result['score']:.3f})</h4>
                    <p><strong>File:</strong> {result['filename']}</p>
                    {f"<p><strong>Page:</strong> {result['page_number']}</p>" if result.get('page_number') else ""}
                    <p><strong>Type:</strong> {result['search_type']}</p>
                    <p><strong>Content:</strong> {result['snippet']}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Show full text in expander
                if st.button(f"📖 Show full text", key=f"show_text_{i}"):
                    st.text_area("Full text", result['text'], height=200, key=f"full_text_{i}")

def chat_tab():
    """AI chat interface."""
    st.header("💬 AI Chat Assistant")
    st.markdown("Ask questions about your documents. The AI will search for relevant information and provide answers with source citations.")
    
    # Initialize session state
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    # Chat controls
    col1, col2 = st.columns([3, 1])
    with col1:
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.session_state.conversation_id = None
            st.rerun()
    
    with col2:
        st.write(f"Messages: {len(st.session_state.chat_history)}")
    
    # Chat input
    user_message = st.text_input(
        "Ask a question about your documents:",
        placeholder="e.g., What are the key findings in the financial reports?",
        key="chat_input"
    )
    
    if st.button("💬 Send", type="primary", use_container_width=True) and user_message:
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_message,
            "timestamp": datetime.now()
        })
        
        # Get AI response
        with st.spinner("AI is thinking..."):
            response = chat_with_documents(user_message, st.session_state.conversation_id)
        
        # Update conversation ID
        if response.get("conversation_id"):
            st.session_state.conversation_id = response["conversation_id"]
        
        # Add AI response to history
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response.get("response", "Sorry, I couldn't process your request."),
            "sources": response.get("sources", []),
            "timestamp": datetime.now()
        })
        
        # Clear input and rerun
        st.rerun()
    
    # Display chat history
    if st.session_state.chat_history:
        st.subheader("💭 Conversation")
        
        for message in reversed(st.session_state.chat_history[-10:]):  # Show last 10 messages
            timestamp = message["timestamp"].strftime("%H:%M:%S")
            
            if message["role"] == "user":
                st.markdown(f"""
                <div class="chat-message user-message">
                    <strong>You ({timestamp}):</strong><br>
                    {message["content"]}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-message assistant-message">
                    <strong>AI Assistant ({timestamp}):</strong><br>
                    {message["content"]}
                </div>
                """, unsafe_allow_html=True)
                
                # Show sources if available
                if message.get("sources"):
                    with st.expander(f"📚 Sources ({len(message['sources'])})"):
                        for source in message["sources"]:
                            st.markdown(f"""
                            <div class="source-citation">
                                <strong>Source {source['id']}:</strong> {source['filename']}<br>
                                {f"Page {source['page_number']}" if source.get('page_number') else ""}<br>
                                <em>Score: {source['score']:.3f}</em><br>
                                <small>{source['snippet']}</small>
                            </div>
                            """, unsafe_allow_html=True)

def library_tab():
    """Document library management."""
    st.header("📋 Document Library")
    st.markdown("Manage your uploaded documents")
    
    # Get documents
    documents = get_documents()
    
    if not documents:
        st.info("No documents uploaded yet. Go to the Upload tab to add some documents.")
        return
    
    st.subheader(f"📚 Your Documents ({len(documents)})")
    
    # Convert to DataFrame for better display
    df_data = []
    for doc in documents:
        df_data.append({
            "ID": doc["id"],
            "Filename": doc["filename"],
            "Title": doc.get("title", ""),
            "Type": doc["mime_type"],
            "Size (KB)": round(doc["file_size"] / 1024, 1),
            "Chunks": doc["chunk_count"],
            "Created": doc["created_at"][:10] if doc.get("created_at") else "",
        })
    
    df = pd.DataFrame(df_data)
    
    # Display table
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "ID": st.column_config.NumberColumn("ID", width="small"),
            "Filename": st.column_config.TextColumn("Filename", width="large"),
            "Size (KB)": st.column_config.NumberColumn("Size (KB)", format="%.1f"),
            "Chunks": st.column_config.NumberColumn("Chunks"),
        }
    )
    
    # Document management
    st.subheader("🛠️ Document Management")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Delete document
        doc_to_delete = st.selectbox(
            "Select document to delete:",
            options=[f"{doc['id']} - {doc['filename']}" for doc in documents],
            format_func=lambda x: x.split(" - ", 1)[1] if " - " in x else x
        )
        
        if st.button("🗑️ Delete Selected Document", type="secondary"):
            if doc_to_delete:
                doc_id = int(doc_to_delete.split(" - ")[0])
                if delete_document(doc_id):
                    st.success("Document deleted successfully!")
                    st.rerun()
                else:
                    st.error("Failed to delete document")
    
    with col2:
        # Statistics
        total_size = sum(doc["file_size"] for doc in documents)
        total_chunks = sum(doc["chunk_count"] for doc in documents)
        
        st.metric("Total Size", f"{total_size / (1024*1024):.1f} MB")
        st.metric("Total Chunks", total_chunks)

if __name__ == "__main__":
    main()
