"""Advanced reranking system for improving search result quality."""

import numpy as np
from typing import List, Dict, Any, Optional
from sentence_transformers import CrossEncoder
from loguru import logger

from backend.models import SearchResult
from backend.config import settings

class SearchReranker:
    """Reranks search results using cross-encoder models for better relevance."""
    
    def __init__(self):
        self.cross_encoder = None
        self.model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        self._load_model()
    
    def _load_model(self):
        """Load the cross-encoder model for reranking."""
        try:
            self.cross_encoder = CrossEncoder(self.model_name)
            logger.info(f"Loaded reranking model: {self.model_name}")
        except Exception as e:
            logger.warning(f"Failed to load reranking model: {e}")
            self.cross_encoder = None
    
    def rerank_results(
        self, 
        query: str, 
        results: List[SearchResult], 
        top_k: Optional[int] = None
    ) -> List[SearchResult]:
        """
        Rerank search results using cross-encoder scoring.
        
        Args:
            query: Original search query
            results: List of search results to rerank
            top_k: Number of top results to return (None for all)
        
        Returns:
            Reranked list of search results
        """
        if not self.cross_encoder or not results:
            return results[:top_k] if top_k else results
        
        try:
            # Prepare query-document pairs for cross-encoder
            pairs = []
            for result in results:
                # Use snippet for faster processing, fallback to full text
                text = result.snippet if len(result.snippet) < 500 else result.text[:500]
                pairs.append([query, text])
            
            # Get cross-encoder scores
            scores = self.cross_encoder.predict(pairs)
            
            # Update result scores with reranking scores
            reranked_results = []
            for i, result in enumerate(results):
                # Combine original score with reranking score
                original_weight = 0.3
                rerank_weight = 0.7
                
                combined_score = (
                    original_weight * result.score + 
                    rerank_weight * float(scores[i])
                )
                
                # Create new result with updated score
                reranked_result = SearchResult(
                    chunk_id=result.chunk_id,
                    document_id=result.document_id,
                    filename=result.filename,
                    title=result.title,
                    text=result.text,
                    page_number=result.page_number,
                    score=combined_score,
                    search_type=f"{result.search_type}_reranked",
                    snippet=result.snippet
                )
                reranked_results.append(reranked_result)
            
            # Sort by new combined score
            reranked_results.sort(key=lambda x: x.score, reverse=True)
            
            logger.info(f"Reranked {len(results)} results")
            return reranked_results[:top_k] if top_k else reranked_results
            
        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            return results[:top_k] if top_k else results
    
    def diversify_results(
        self, 
        results: List[SearchResult], 
        diversity_threshold: float = 0.8
    ) -> List[SearchResult]:
        """
        Diversify results to avoid too many similar chunks from the same document.
        
        Args:
            results: List of search results
            diversity_threshold: Similarity threshold for diversification
        
        Returns:
            Diversified list of results
        """
        if not results:
            return results
        
        diversified = []
        document_counts = {}
        max_per_document = 3  # Maximum results per document
        
        for result in results:
            doc_id = result.document_id
            doc_count = document_counts.get(doc_id, 0)
            
            # Add result if we haven't exceeded the per-document limit
            if doc_count < max_per_document:
                diversified.append(result)
                document_counts[doc_id] = doc_count + 1
            
            # Stop if we have enough diverse results
            if len(diversified) >= len(results):
                break
        
        return diversified
    
    def explain_ranking(
        self, 
        query: str, 
        result: SearchResult
    ) -> Dict[str, Any]:
        """
        Provide explanation for why a result was ranked highly.
        
        Args:
            query: Search query
            result: Search result to explain
        
        Returns:
            Dictionary with ranking explanation
        """
        explanation = {
            "score": result.score,
            "search_type": result.search_type,
            "factors": []
        }
        
        # Analyze query-result matching
        query_terms = set(query.lower().split())
        result_terms = set(result.text.lower().split())
        
        # Term overlap
        overlap = query_terms.intersection(result_terms)
        if overlap:
            explanation["factors"].append({
                "factor": "keyword_match",
                "value": len(overlap) / len(query_terms),
                "description": f"Matches {len(overlap)} out of {len(query_terms)} query terms"
            })
        
        # Document relevance
        explanation["factors"].append({
            "factor": "document_type",
            "value": result.filename.split('.')[-1] if '.' in result.filename else "unknown",
            "description": f"Document type: {result.filename.split('.')[-1] if '.' in result.filename else 'unknown'}"
        })
        
        # Text length (longer chunks might be more informative)
        text_length_score = min(len(result.text) / 1000, 1.0)  # Normalize to 0-1
        explanation["factors"].append({
            "factor": "content_length",
            "value": text_length_score,
            "description": f"Content length: {len(result.text)} characters"
        })
        
        return explanation

class QueryExpander:
    """Expands queries with synonyms and related terms for better recall."""
    
    def __init__(self):
        # Simple synonym mapping - in production, use a proper thesaurus or word embeddings
        self.synonyms = {
            "financial": ["monetary", "economic", "fiscal", "budget"],
            "report": ["document", "analysis", "summary", "study"],
            "revenue": ["income", "earnings", "sales", "profit"],
            "cost": ["expense", "expenditure", "spending", "outlay"],
            "customer": ["client", "consumer", "user", "buyer"],
            "product": ["item", "service", "offering", "solution"],
            "market": ["industry", "sector", "segment", "marketplace"],
            "growth": ["increase", "expansion", "development", "progress"],
            "strategy": ["plan", "approach", "method", "tactics"],
            "performance": ["results", "outcomes", "metrics", "achievement"]
        }
    
    def expand_query(self, query: str, max_expansions: int = 3) -> str:
        """
        Expand query with synonyms and related terms.
        
        Args:
            query: Original query
            max_expansions: Maximum number of synonym expansions per term
        
        Returns:
            Expanded query string
        """
        words = query.lower().split()
        expanded_terms = []
        
        for word in words:
            expanded_terms.append(word)
            
            # Add synonyms if available
            if word in self.synonyms:
                synonyms = self.synonyms[word][:max_expansions]
                expanded_terms.extend(synonyms)
        
        return " ".join(expanded_terms)
    
    def extract_key_phrases(self, query: str) -> List[str]:
        """
        Extract key phrases from query for better matching.
        
        Args:
            query: Search query
        
        Returns:
            List of key phrases
        """
        # Simple phrase extraction - in production, use NLP libraries
        phrases = []
        
        # Add the full query as a phrase
        phrases.append(query)
        
        # Add individual words (filtered)
        stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
        words = [word.lower() for word in query.split() if word.lower() not in stop_words]
        phrases.extend(words)
        
        # Add bigrams
        for i in range(len(words) - 1):
            bigram = f"{words[i]} {words[i+1]}"
            phrases.append(bigram)
        
        return phrases

# Global instances
search_reranker = SearchReranker()
query_expander = QueryExpander()
