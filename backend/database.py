"""Database connection and session management."""

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool
from contextlib import contextmanager
from typing import Generator
import os

from backend.config import settings
from backend.models import Base

# Create engine with SQLite FTS5 support
engine = create_engine(
    settings.DATABASE_URL,
    connect_args={
        "check_same_thread": False,  # Allow SQLite to be used with multiple threads
    },
    poolclass=StaticPool,
    echo=False  # Set to True for SQL debugging
)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def create_tables():
    """Create all database tables and FTS5 virtual table."""
    Base.metadata.create_all(bind=engine)
    
    # Create FTS5 virtual table for full-text search
    with engine.connect() as conn:
        # Check if FTS table exists
        result = conn.execute(text("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name='chunks_fts'
        """)).fetchone()
        
        if not result:
            # Create FTS5 virtual table
            conn.execute(text("""
                CREATE VIRTUAL TABLE chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    document_id UNINDEXED,
                    text,
                    content='chunks',
                    content_rowid='id'
                )
            """))
            
            # Create triggers to keep FTS table in sync
            conn.execute(text("""
                CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(chunk_id, document_id, text)
                    VALUES (new.id, new.document_id, new.text);
                END
            """))
            
            conn.execute(text("""
                CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
                    DELETE FROM chunks_fts WHERE chunk_id = old.id;
                END
            """))
            
            conn.execute(text("""
                CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
                    DELETE FROM chunks_fts WHERE chunk_id = old.id;
                    INSERT INTO chunks_fts(chunk_id, document_id, text)
                    VALUES (new.id, new.document_id, new.text);
                END
            """))
            
        conn.commit()

def get_db() -> Generator[Session, None, None]:
    """Dependency to get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Context manager for database sessions."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_database():
    """Initialize database with tables and indexes."""
    create_tables()
    print("Database initialized successfully")

if __name__ == "__main__":
    init_database()
