"""Embedding generation and vector operations."""

import numpy as np
import pickle
from typing import List, Optional, Dict, Any
from pathlib import Path
import faiss
from sentence_transformers import SentenceTransformer
from loguru import logger

from backend.config import settings

class EmbeddingManager:
    """Manages text embeddings and vector search operations."""
    
    def __init__(self):
        self.model = None
        self.index = None
        self.chunk_id_map = {}  # Maps FAISS index positions to chunk IDs
        self._load_model()
        self._load_or_create_index()
    
    def _load_model(self):
        """Load the embedding model."""
        try:
            # Try to use nomic-embed-text if available
            model_name = "nomic-ai/nomic-embed-text-v1"
            try:
                self.model = SentenceTransformer(model_name)
                logger.info(f"Loaded embedding model: {model_name}")
            except Exception:
                # Fallback to a reliable model
                model_name = settings.EMBEDDING_MODEL
                self.model = SentenceTransformer(model_name)
                logger.info(f"Loaded fallback embedding model: {model_name}")
                
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    def _load_or_create_index(self):
        """Load existing FAISS index or create new one."""
        index_path = Path(settings.VECTOR_INDEX_PATH)
        map_path = index_path.with_suffix('.pkl')
        
        if index_path.exists() and map_path.exists():
            try:
                # Load existing index
                self.index = faiss.read_index(str(index_path))
                with open(map_path, 'rb') as f:
                    self.chunk_id_map = pickle.load(f)
                logger.info(f"Loaded existing FAISS index with {self.index.ntotal} vectors")
            except Exception as e:
                logger.warning(f"Failed to load existing index: {e}")
                self._create_new_index()
        else:
            self._create_new_index()
    
    def _create_new_index(self):
        """Create a new FAISS index."""
        # Create FAISS index for cosine similarity
        self.index = faiss.IndexFlatIP(settings.EMBEDDING_DIMENSION)
        self.chunk_id_map = {}
        logger.info("Created new FAISS index")
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        try:
            embedding = self.model.encode([text], normalize_embeddings=True)[0]
            return embedding.astype(np.float32)
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise
    
    def generate_embeddings_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts."""
        try:
            embeddings = self.model.encode(texts, normalize_embeddings=True)
            return embeddings.astype(np.float32)
        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            raise
    
    def add_embeddings(self, chunk_ids: List[int], texts: List[str]):
        """Add embeddings to the index."""
        if not texts:
            return
        
        # Generate embeddings
        embeddings = self.generate_embeddings_batch(texts)
        
        # Add to FAISS index
        current_size = self.index.ntotal
        self.index.add(embeddings)
        
        # Update chunk ID mapping
        for i, chunk_id in enumerate(chunk_ids):
            self.chunk_id_map[current_size + i] = chunk_id
        
        logger.info(f"Added {len(texts)} embeddings to index")
    
    def search_similar(self, query: str, k: int = 10, threshold: float = None) -> List[Dict[str, Any]]:
        """Search for similar chunks using vector similarity."""
        if self.index.ntotal == 0:
            return []
        
        try:
            # Generate query embedding
            query_embedding = self.generate_embedding(query)
            
            # Search FAISS index
            scores, indices = self.index.search(
                query_embedding.reshape(1, -1), 
                min(k, self.index.ntotal)
            )
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:  # FAISS returns -1 for invalid results
                    continue
                
                # Apply threshold if specified
                if threshold and score < threshold:
                    continue
                
                chunk_id = self.chunk_id_map.get(idx)
                if chunk_id:
                    results.append({
                        'chunk_id': chunk_id,
                        'score': float(score),
                        'search_type': 'semantic'
                    })
            
            return results
            
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []
    
    def remove_embeddings(self, chunk_ids: List[int]):
        """Remove embeddings from index (requires rebuilding)."""
        # FAISS doesn't support efficient deletion, so we need to rebuild
        # This is acceptable for the MVP but should be optimized later
        remaining_ids = []
        remaining_positions = []
        
        for pos, chunk_id in self.chunk_id_map.items():
            if chunk_id not in chunk_ids:
                remaining_ids.append(chunk_id)
                remaining_positions.append(pos)
        
        if remaining_positions:
            # Extract remaining vectors
            remaining_vectors = np.array([
                self.index.reconstruct(pos) for pos in remaining_positions
            ])
            
            # Create new index
            self._create_new_index()
            
            # Re-add remaining vectors
            self.index.add(remaining_vectors)
            self.chunk_id_map = {i: chunk_id for i, chunk_id in enumerate(remaining_ids)}
        else:
            # No vectors remaining
            self._create_new_index()
        
        logger.info(f"Removed embeddings for {len(chunk_ids)} chunks")
    
    def save_index(self):
        """Save the FAISS index and mapping to disk."""
        try:
            index_path = Path(settings.VECTOR_INDEX_PATH)
            map_path = index_path.with_suffix('.pkl')
            
            # Ensure directory exists
            index_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save FAISS index
            faiss.write_index(self.index, str(index_path))
            
            # Save chunk ID mapping
            with open(map_path, 'wb') as f:
                pickle.dump(self.chunk_id_map, f)
            
            logger.info(f"Saved FAISS index with {self.index.ntotal} vectors")
            
        except Exception as e:
            logger.error(f"Failed to save index: {e}")
            raise
    
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        return {
            'total_vectors': self.index.ntotal if self.index else 0,
            'dimension': settings.EMBEDDING_DIMENSION,
            'model_name': self.model.get_sentence_embedding_dimension() if self.model else None
        }

# Global embedding manager instance
embedding_manager = EmbeddingManager()
