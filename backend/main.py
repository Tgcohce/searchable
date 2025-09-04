"""FastAPI backend server for the document search and RAG system."""

import os
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional
import tempfile
import uuid

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn
from loguru import logger

from backend.config import settings
from backend.database import init_database, get_db_session
from backend.models import Document, Chunk
from backend.document_processor import DocumentProcessor
from backend.embeddings import embedding_manager
from backend.search_engine import search_engine
from backend.rag_chatbot import rag_chatbot, ChatMessage

# Initialize FastAPI app
app = FastAPI(
    title="Document Search & RAG API",
    description="Privacy-first document search engine with AI chatbot capabilities",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class SearchRequest(BaseModel):
    query: str
    max_results: Optional[int] = 20
    search_type: Optional[str] = "hybrid"  # keyword, semantic, hybrid
    filters: Optional[Dict[str, Any]] = None

class SearchResponse(BaseModel):
    results: List[Dict[str, Any]]
    total_results: int
    search_type: str
    query: str

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    search_filters: Optional[Dict[str, Any]] = None

class ChatResponse(BaseModel):
    response: str
    sources: List[Dict[str, Any]]
    conversation_id: str

class UploadResponse(BaseModel):
    success: bool
    message: str
    document_id: Optional[int] = None
    filename: str
    chunks_created: int

class SystemStatus(BaseModel):
    status: str
    database_initialized: bool
    total_documents: int
    total_chunks: int
    embedding_stats: Dict[str, Any]

# Initialize components
document_processor = DocumentProcessor()

@app.on_event("startup")
async def startup_event():
    """Initialize the system on startup."""
    try:
        # Initialize database
        init_database()
        
        # Ensure upload directory exists
        Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
        
        logger.info("Document search system initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize system: {e}")
        raise

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with system information."""
    return {
        "message": "Document Search & RAG API",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/status", response_model=SystemStatus)
async def get_system_status():
    """Get system status and statistics."""
    try:
        with get_db_session() as db:
            doc_count = db.query(Document).count()
            chunk_count = db.query(Chunk).count()
        
        embedding_stats = embedding_manager.get_stats()
        
        return SystemStatus(
            status="healthy",
            database_initialized=True,
            total_documents=doc_count,
            total_chunks=chunk_count,
            embedding_stats=embedding_stats
        )
        
    except Exception as e:
        logger.error(f"Failed to get system status: {e}")
        raise HTTPException(status_code=500, detail="Failed to get system status")

@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    # Check file size
    if file.size and file.size > settings.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413, 
            detail=f"File too large. Maximum size: {settings.MAX_FILE_SIZE} bytes"
        )
    
    temp_file_path = None
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as temp_file:
            temp_file_path = temp_file.name
            shutil.copyfileobj(file.file, temp_file)
        
        # Check if document already exists (by hash)
        with open(temp_file_path, 'rb') as f:
            file_content = f.read()
        
        file_hash = Document.calculate_sha256(file_content)
        
        with get_db_session() as db:
            existing_doc = db.query(Document).filter(Document.sha256 == file_hash).first()
            if existing_doc:
                return UploadResponse(
                    success=True,
                    message="Document already exists in the system",
                    document_id=existing_doc.id,
                    filename=file.filename,
                    chunks_created=len(existing_doc.chunks)
                )
        
        # Process the document
        document, text_chunks = document_processor.process_file(temp_file_path, file.filename)
        
        # Save document to database
        with get_db_session() as db:
            db.add(document)
            db.commit()
            db.refresh(document)
            
            # Create chunks
            chunk_objects = []
            chunk_texts = []
            chunk_ids = []
            
            for i, chunk_data in enumerate(text_chunks):
                chunk = Chunk(
                    document_id=document.id,
                    chunk_index=i,
                    text=chunk_data['text'],
                    page_number=chunk_data.get('page_number')
                )
                chunk_objects.append(chunk)
                chunk_texts.append(chunk_data['text'])
            
            # Save chunks to database
            db.add_all(chunk_objects)
            db.commit()
            
            # Get chunk IDs for embedding
            for chunk in chunk_objects:
                db.refresh(chunk)
                chunk_ids.append(chunk.id)
        
        # Generate and store embeddings
        if chunk_texts:
            embedding_manager.add_embeddings(chunk_ids, chunk_texts)
            embedding_manager.save_index()
        
        # Copy file to permanent storage
        permanent_path = Path(settings.UPLOAD_DIR) / f"{document.id}_{file.filename}"
        shutil.copy2(temp_file_path, permanent_path)
        
        # Update document path
        with get_db_session() as db:
            document = db.query(Document).filter(Document.id == document.id).first()
            document.path = str(permanent_path)
            db.commit()
        
        logger.info(f"Successfully processed document: {file.filename}")
        
        return UploadResponse(
            success=True,
            message="Document uploaded and processed successfully",
            document_id=document.id,
            filename=file.filename,
            chunks_created=len(chunk_objects)
        )
        
    except Exception as e:
        logger.error(f"Failed to process upload: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")
        
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            os.unlink(temp_file_path)

@app.post("/search", response_model=SearchResponse)
async def search_documents(request: SearchRequest):
    """Search documents using hybrid search."""
    try:
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        # Perform search
        results = search_engine.search(
            query=request.query,
            max_results=request.max_results,
            search_type=request.search_type,
            filters=request.filters
        )
        
        # Convert results to dictionaries
        result_dicts = [result.to_dict() for result in results]
        
        return SearchResponse(
            results=result_dicts,
            total_results=len(result_dicts),
            search_type=request.search_type,
            query=request.query
        )
        
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.post("/chat", response_model=ChatResponse)
async def chat_with_documents(request: ChatRequest):
    """Chat with documents using RAG."""
    try:
        if not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        
        # Generate conversation ID if not provided
        conversation_id = request.conversation_id or str(uuid.uuid4())
        
        # Get response from RAG chatbot
        response = rag_chatbot.chat(
            user_message=request.message,
            conversation_id=conversation_id,
            search_filters=request.search_filters
        )
        
        return ChatResponse(
            response=response.content,
            sources=response.sources or [],
            conversation_id=conversation_id
        )
        
    except Exception as e:
        logger.error(f"Chat failed: {e}")
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")

@app.get("/documents", response_model=List[Dict[str, Any]])
async def list_documents(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0)
):
    """List uploaded documents."""
    try:
        with get_db_session() as db:
            documents = db.query(Document).offset(offset).limit(limit).all()
            
            result = []
            for doc in documents:
                result.append({
                    "id": doc.id,
                    "filename": doc.filename,
                    "title": doc.title,
                    "mime_type": doc.mime_type,
                    "file_size": doc.file_size,
                    "page_count": doc.page_count,
                    "chunk_count": len(doc.chunks),
                    "created_at": doc.created_at.isoformat() if doc.created_at else None,
                    "updated_at": doc.updated_at.isoformat() if doc.updated_at else None
                })
            
            return result
            
    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        raise HTTPException(status_code=500, detail="Failed to list documents")

@app.delete("/documents/{document_id}")
async def delete_document(document_id: int):
    """Delete a document and its chunks."""
    try:
        with get_db_session() as db:
            document = db.query(Document).filter(Document.id == document_id).first()
            if not document:
                raise HTTPException(status_code=404, detail="Document not found")
            
            # Get chunk IDs for embedding removal
            chunk_ids = [chunk.id for chunk in document.chunks]
            
            # Delete file from storage
            if os.path.exists(document.path):
                os.unlink(document.path)
            
            # Delete from database (cascades to chunks)
            db.delete(document)
            db.commit()
        
        # Remove embeddings
        if chunk_ids:
            embedding_manager.remove_embeddings(chunk_ids)
            embedding_manager.save_index()
        
        return {"success": True, "message": "Document deleted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete document: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete document")

@app.get("/suggestions")
async def get_search_suggestions(q: str = Query(..., min_length=1)):
    """Get search suggestions."""
    try:
        suggestions = search_engine.get_search_suggestions(q, limit=5)
        return {"suggestions": suggestions}
        
    except Exception as e:
        logger.error(f"Failed to get suggestions: {e}")
        return {"suggestions": []}

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=settings.LOG_LEVEL.lower()
    )
