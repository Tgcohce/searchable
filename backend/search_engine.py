"""Hybrid search engine combining keyword and semantic search."""

import sqlite3
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
from sqlalchemy import text
from loguru import logger

from backend.models import Document, Chunk, SearchResult
from backend.database import get_db_session
from backend.embeddings import embedding_manager
from backend.config import settings
from backend.reranker import search_reranker, query_expander

class HybridSearchEngine:
    """Combines keyword (FTS5) and semantic (vector) search."""
    
    def __init__(self):
        self.keyword_weight = 0.4
        self.semantic_weight = 0.6
    
    def search(
        self, 
        query: str, 
        max_results: int = None, 
        search_type: str = "hybrid",
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        Perform hybrid search combining keyword and semantic results.
        
        Args:
            query: Search query string
            max_results: Maximum number of results to return
            search_type: 'keyword', 'semantic', or 'hybrid'
            filters: Optional filters (file_type, date_range, etc.)
        
        Returns:
            List of SearchResult objects sorted by relevance
        """
        max_results = max_results or settings.MAX_SEARCH_RESULTS
        
        if search_type == "keyword":
            return self._keyword_search(query, max_results, filters)
        elif search_type == "semantic":
            return self._semantic_search(query, max_results, filters)
        else:  # hybrid
            return self._hybrid_search(query, max_results, filters)
    
    def _keyword_search(
        self, 
        query: str, 
        max_results: int, 
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Perform FTS5 keyword search."""
        results = []
        
        try:
            with get_db_session() as db:
                # Prepare FTS5 query (escape special characters)
                fts_query = self._prepare_fts_query(query)
                
                # Build SQL query with optional filters
                sql_query = """
                    SELECT 
                        c.id as chunk_id,
                        c.document_id,
                        c.text,
                        c.page_number,
                        d.filename,
                        d.title,
                        rank
                    FROM chunks_fts 
                    JOIN chunks c ON chunks_fts.chunk_id = c.id
                    JOIN documents d ON c.document_id = d.id
                    WHERE chunks_fts MATCH :query
                """
                
                # Add filters
                params = {"query": fts_query}
                if filters:
                    sql_query, params = self._apply_filters(sql_query, params, filters)
                
                sql_query += " ORDER BY rank LIMIT :limit"
                params["limit"] = max_results
                
                # Execute query
                result = db.execute(text(sql_query), params)
                
                for row in result:
                    search_result = SearchResult(
                        chunk_id=row.chunk_id,
                        document_id=row.document_id,
                        filename=row.filename,
                        title=row.title,
                        text=row.text,
                        page_number=row.page_number,
                        score=1.0,  # FTS5 rank is not normalized
                        search_type="keyword"
                    )
                    results.append(search_result)
        
        except Exception as e:
            logger.error(f"Keyword search failed: {e}")
        
        return results
    
    def _semantic_search(
        self, 
        query: str, 
        max_results: int, 
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Perform vector similarity search."""
        results = []
        
        try:
            # Get similar chunks from vector index
            vector_results = embedding_manager.search_similar(
                query, 
                k=max_results * 2,  # Get more to account for filtering
                threshold=settings.SIMILARITY_THRESHOLD
            )
            
            if not vector_results:
                return results
            
            # Get chunk details from database
            chunk_ids = [r['chunk_id'] for r in vector_results]
            
            with get_db_session() as db:
                sql_query = """
                    SELECT 
                        c.id as chunk_id,
                        c.document_id,
                        c.text,
                        c.page_number,
                        d.filename,
                        d.title
                    FROM chunks c
                    JOIN documents d ON c.document_id = d.id
                    WHERE c.id IN :chunk_ids
                """
                
                params = {"chunk_ids": tuple(chunk_ids)}
                
                # Add filters
                if filters:
                    sql_query, params = self._apply_filters(sql_query, params, filters)
                
                result = db.execute(text(sql_query), params)
                chunk_data = {row.chunk_id: row for row in result}
                
                # Combine vector results with database data
                for vector_result in vector_results:
                    chunk_id = vector_result['chunk_id']
                    if chunk_id in chunk_data:
                        row = chunk_data[chunk_id]
                        search_result = SearchResult(
                            chunk_id=chunk_id,
                            document_id=row.document_id,
                            filename=row.filename,
                            title=row.title,
                            text=row.text,
                            page_number=row.page_number,
                            score=vector_result['score'],
                            search_type="semantic"
                        )
                        results.append(search_result)
                        
                        if len(results) >= max_results:
                            break
        
        except Exception as e:
            logger.error(f"Semantic search failed: {e}")
        
        return results
    
    def _hybrid_search(
        self, 
        query: str, 
        max_results: int, 
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Combine keyword and semantic search results."""
        # Expand query for better recall
        expanded_query = query_expander.expand_query(query)
        
        # Get results from both search methods
        keyword_results = self._keyword_search(expanded_query, max_results, filters)
        semantic_results = self._semantic_search(query, max_results, filters)  # Use original query for semantic
        
        # Combine and rerank results
        combined_results = self._merge_and_rerank(
            keyword_results, 
            semantic_results, 
            max_results * 2  # Get more for reranking
        )
        
        # Apply advanced reranking
        reranked_results = search_reranker.rerank_results(query, combined_results, max_results)
        
        # Diversify results to avoid too many from same document
        final_results = search_reranker.diversify_results(reranked_results)
        
        return final_results[:max_results]
    
    def _merge_and_rerank(
        self, 
        keyword_results: List[SearchResult], 
        semantic_results: List[SearchResult], 
        max_results: int
    ) -> List[SearchResult]:
        """Merge and rerank results from different search methods."""
        # Create a map to combine results for the same chunk
        result_map = {}
        
        # Add keyword results
        for result in keyword_results:
            result_map[result.chunk_id] = result
            result.score = result.score * self.keyword_weight
        
        # Add semantic results (combine scores if chunk already exists)
        for result in semantic_results:
            if result.chunk_id in result_map:
                # Combine scores
                existing = result_map[result.chunk_id]
                existing.score += result.score * self.semantic_weight
                existing.search_type = "hybrid"
            else:
                result.score = result.score * self.semantic_weight
                result_map[result.chunk_id] = result
        
        # Sort by combined score and return top results
        final_results = list(result_map.values())
        final_results.sort(key=lambda x: x.score, reverse=True)
        
        return final_results[:max_results]
    
    def _prepare_fts_query(self, query: str) -> str:
        """Prepare query for FTS5 search."""
        # Escape special FTS5 characters and add wildcards
        query = query.replace('"', '""')  # Escape quotes
        
        # Split into terms and add wildcards
        terms = query.split()
        fts_terms = []
        
        for term in terms:
            if len(term) > 2:  # Only add wildcards to longer terms
                fts_terms.append(f'"{term}"*')
            else:
                fts_terms.append(f'"{term}"')
        
        return " ".join(fts_terms)
    
    def _apply_filters(
        self, 
        sql_query: str, 
        params: Dict[str, Any], 
        filters: Dict[str, Any]
    ) -> tuple:
        """Apply search filters to SQL query."""
        conditions = []
        
        # File type filter
        if filters.get('file_type'):
            conditions.append("d.mime_type = :file_type")
            params['file_type'] = filters['file_type']
        
        # Date range filter
        if filters.get('date_from'):
            conditions.append("d.created_at >= :date_from")
            params['date_from'] = filters['date_from']
        
        if filters.get('date_to'):
            conditions.append("d.created_at <= :date_to")
            params['date_to'] = filters['date_to']
        
        # Document ID filter
        if filters.get('document_ids'):
            conditions.append("d.id IN :document_ids")
            params['document_ids'] = tuple(filters['document_ids'])
        
        # Add conditions to query
        if conditions:
            sql_query += " AND " + " AND ".join(conditions)
        
        return sql_query, params
    
    def get_search_suggestions(self, partial_query: str, limit: int = 5) -> List[str]:
        """Get search suggestions based on partial query."""
        suggestions = []
        
        try:
            with get_db_session() as db:
                # Simple suggestion based on existing document titles and text
                sql_query = """
                    SELECT DISTINCT d.title
                    FROM documents d
                    WHERE d.title LIKE :query
                    LIMIT :limit
                """
                
                result = db.execute(text(sql_query), {
                    'query': f'%{partial_query}%',
                    'limit': limit
                })
                
                suggestions = [row.title for row in result if row.title]
        
        except Exception as e:
            logger.error(f"Failed to get search suggestions: {e}")
        
        return suggestions

# Global search engine instance
search_engine = HybridSearchEngine()
