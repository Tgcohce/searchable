"""Database migration script for moving from SQLite to PostgreSQL."""

import argparse
import sys
from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
import numpy as np
import pickle

# Add backend to path
sys.path.append(str(Path(__file__).parent.parent / "backend"))

from backend.models import Base, Document, Chunk
from backend.embeddings import embedding_manager

def migrate_database(source_url: str, target_url: str):
    """Migrate database from source to target."""
    print(f"Migrating from {source_url} to {target_url}")
    
    # Create engines
    source_engine = create_engine(source_url)
    target_engine = create_engine(target_url)
    
    # Create target tables
    Base.metadata.create_all(target_engine)
    
    # Create sessions
    SourceSession = sessionmaker(bind=source_engine)
    TargetSession = sessionmaker(bind=target_engine)
    
    source_session = SourceSession()
    target_session = TargetSession()
    
    try:
        # Migrate documents
        print("Migrating documents...")
        documents = source_session.query(Document).all()
        
        for doc in documents:
            new_doc = Document(
                id=doc.id,
                path=doc.path,
                filename=doc.filename,
                sha256=doc.sha256,
                title=doc.title,
                mime_type=doc.mime_type,
                file_size=doc.file_size,
                page_count=doc.page_count,
                created_at=doc.created_at,
                updated_at=doc.updated_at
            )
            target_session.merge(new_doc)
        
        target_session.commit()
        print(f"Migrated {len(documents)} documents")
        
        # Migrate chunks
        print("Migrating chunks...")
        chunks = source_session.query(Chunk).all()
        
        for chunk in chunks:
            new_chunk = Chunk(
                id=chunk.id,
                document_id=chunk.document_id,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                page_number=chunk.page_number,
                coordinates=chunk.coordinates,
                embedding_vector=chunk.embedding_vector,
                created_at=chunk.created_at
            )
            target_session.merge(new_chunk)
        
        target_session.commit()
        print(f"Migrated {len(chunks)} chunks")
        
        # Create FTS index for PostgreSQL
        if "postgresql" in target_url:
            print("Creating full-text search index...")
            target_session.execute(text("""
                CREATE INDEX IF NOT EXISTS chunks_text_fts 
                ON chunks USING gin(to_tsvector('english', text))
            """))
            target_session.commit()
        
        print("Migration completed successfully!")
        
    except Exception as e:
        print(f"Migration failed: {e}")
        target_session.rollback()
        raise
    finally:
        source_session.close()
        target_session.close()

def main():
    """Main migration function."""
    parser = argparse.ArgumentParser(description="Migrate database between different backends")
    parser.add_argument("--from", dest="source", required=True, help="Source database URL")
    parser.add_argument("--to", dest="target", required=True, help="Target database URL")
    
    args = parser.parse_args()
    
    try:
        migrate_database(args.source, args.target)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
