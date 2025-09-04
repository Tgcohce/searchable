"""Database models for the document search system."""

from sqlalchemy import Column, Integer, String, DateTime, Text, LargeBinary, Float, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import hashlib
from datetime import datetime
from typing import Optional

Base = declarative_base()

class Document(Base):
    """Document metadata table."""
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, index=True)
    path = Column(String(500), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    sha256 = Column(String(64), nullable=False, unique=True, index=True)
    title = Column(String(500), nullable=True)
    mime_type = Column(String(100), nullable=False)
    file_size = Column(Integer, nullable=False)
    page_count = Column(Integer, nullable=True)  # For PDFs
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationship to chunks
    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")
    
    @classmethod
    def calculate_sha256(cls, file_content: bytes) -> str:
        """Calculate SHA256 hash of file content."""
        return hashlib.sha256(file_content).hexdigest()
    
    def __repr__(self):
        return f"<Document(id={self.id}, filename='{self.filename}', mime_type='{self.mime_type}')>"

class Chunk(Base):
    """Text chunks extracted from documents with embeddings."""
    __tablename__ = "chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)  # Order within document
    text = Column(Text, nullable=False)
    page_number = Column(Integer, nullable=True)  # For PDFs
    coordinates = Column(String(100), nullable=True)  # x,y,w,h for position
    embedding_vector = Column(LargeBinary, nullable=True)  # Serialized numpy array
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationship to document
    document = relationship("Document", back_populates="chunks")
    
    def __repr__(self):
        return f"<Chunk(id={self.id}, document_id={self.document_id}, chunk_index={self.chunk_index})>"

class SearchResult:
    """Search result model (not stored in DB)."""
    
    def __init__(
        self,
        chunk_id: int,
        document_id: int,
        filename: str,
        title: Optional[str],
        text: str,
        page_number: Optional[int],
        score: float,
        search_type: str,  # 'keyword', 'semantic', 'hybrid'
        snippet: str = None
    ):
        self.chunk_id = chunk_id
        self.document_id = document_id
        self.filename = filename
        self.title = title or filename
        self.text = text
        self.page_number = page_number
        self.score = score
        self.search_type = search_type
        self.snippet = snippet or text[:200] + "..." if len(text) > 200 else text
    
    def to_dict(self):
        """Convert to dictionary for JSON serialization."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "title": self.title,
            "text": self.text,
            "page_number": self.page_number,
            "score": self.score,
            "search_type": self.search_type,
            "snippet": self.snippet
        }
