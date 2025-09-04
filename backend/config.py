"""Configuration settings for the document search system."""

import os
from pathlib import Path
try:
    from pydantic_settings import BaseSettings
except ImportError:
    from pydantic import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # Database settings
    DATABASE_URL: str = "sqlite:///./data/documents.db"
    VECTOR_INDEX_PATH: str = "./data/faiss_index"
    
    # File storage
    UPLOAD_DIR: str = "./data/uploads"
    MAX_FILE_SIZE: int = 50 * 1024 * 1024  # 50MB
    
    # Embedding model settings
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"  # Fallback if nomic not available
    EMBEDDING_DIMENSION: int = 384
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    
    # Search settings
    MAX_SEARCH_RESULTS: int = 20
    SIMILARITY_THRESHOLD: float = 0.7
    
    # LLM settings (configurable)
    LLM_PROVIDER: str = "openai"  # openai, anthropic, local
    OPENAI_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    LOCAL_LLM_URL: Optional[str] = None
    
    # OCR settings
    OCR_LANGUAGE: str = "eng"
    OCR_DPI: int = 300
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Create necessary directories
        Path(self.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.VECTOR_INDEX_PATH).parent.mkdir(parents=True, exist_ok=True)
        Path("./data").mkdir(exist_ok=True)

settings = Settings()
