"""RAG (Retrieval-Augmented Generation) chatbot with mandatory source citations."""

import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from loguru import logger

from backend.search_engine import search_engine
from backend.models import SearchResult
from backend.config import settings

@dataclass
class ChatMessage:
    """Represents a chat message."""
    role: str  # 'user' or 'assistant'
    content: str
    sources: Optional[List[Dict[str, Any]]] = None

class RAGChatbot:
    """RAG-powered chatbot that always cites sources."""
    
    def __init__(self):
        self.conversation_history = []
        self.max_context_chunks = 5
        self.min_relevance_score = 0.3
    
    def chat(
        self, 
        user_message: str, 
        conversation_id: Optional[str] = None,
        search_filters: Optional[Dict[str, Any]] = None
    ) -> ChatMessage:
        """
        Process user message and generate response with source citations.
        
        Args:
            user_message: User's question or message
            conversation_id: Optional conversation ID for context
            search_filters: Optional filters for document search
        
        Returns:
            ChatMessage with response and sources
        """
        try:
            # Step 1: Retrieve relevant documents
            search_results = self._retrieve_context(user_message, search_filters)
            
            # Step 2: Check if we have relevant results
            if not search_results:
                return ChatMessage(
                    role="assistant",
                    content="No relevant documents found. Please try rephrasing your question or check if the relevant documents have been uploaded.",
                    sources=[]
                )
            
            # Step 3: Generate response using retrieved context
            response_content, sources = self._generate_response(user_message, search_results)
            
            # Step 4: Create response message
            response = ChatMessage(
                role="assistant",
                content=response_content,
                sources=sources
            )
            
            # Step 5: Update conversation history
            self.conversation_history.append(ChatMessage(role="user", content=user_message))
            self.conversation_history.append(response)
            
            # Keep conversation history manageable
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]
            
            return response
            
        except Exception as e:
            logger.error(f"RAG chat failed: {e}")
            return ChatMessage(
                role="assistant",
                content="I encountered an error while processing your request. Please try again.",
                sources=[]
            )
    
    def _retrieve_context(
        self, 
        query: str, 
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Retrieve relevant document chunks for the query."""
        try:
            # Use hybrid search to get the most relevant chunks
            search_results = search_engine.search(
                query=query,
                max_results=self.max_context_chunks * 2,  # Get more to filter
                search_type="hybrid",
                filters=filters
            )
            
            # Filter by relevance score
            relevant_results = [
                result for result in search_results 
                if result.score >= self.min_relevance_score
            ]
            
            # Return top chunks
            return relevant_results[:self.max_context_chunks]
            
        except Exception as e:
            logger.error(f"Context retrieval failed: {e}")
            return []
    
    def _generate_response(
        self, 
        user_message: str, 
        search_results: List[SearchResult]
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Generate response using LLM with retrieved context.
        
        Returns:
            Tuple of (response_content, sources)
        """
        # Prepare context from search results
        context_chunks = []
        sources = []
        
        for i, result in enumerate(search_results):
            context_chunks.append(f"[Source {i+1}] {result.text}")
            sources.append({
                "id": i + 1,
                "filename": result.filename,
                "title": result.title,
                "page_number": result.page_number,
                "chunk_id": result.chunk_id,
                "score": result.score,
                "snippet": result.snippet
            })
        
        context_text = "\n\n".join(context_chunks)
        
        # Create prompt with strict citation requirements
        system_prompt = """You are a helpful assistant that answers questions based on provided document context. 

CRITICAL RULES:
1. You MUST base your answer ONLY on the provided context
2. You MUST cite sources using [Source X] format for every claim
3. If the context doesn't contain enough information to answer the question, say so explicitly
4. Never make up information not present in the context
5. Always provide specific source citations in your response

Format your response clearly and cite sources throughout your answer."""

        user_prompt = f"""Context from documents:
{context_text}

Question: {user_message}

Please provide a comprehensive answer based on the context above, making sure to cite sources using [Source X] format for each piece of information you reference."""

        # Generate response using configured LLM
        response_content = self._call_llm(system_prompt, user_prompt)
        
        return response_content, sources
    
    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Call the configured LLM provider."""
        try:
            if settings.LLM_PROVIDER == "openai":
                return self._call_openai(system_prompt, user_prompt)
            elif settings.LLM_PROVIDER == "anthropic":
                return self._call_anthropic(system_prompt, user_prompt)
            elif settings.LLM_PROVIDER == "local":
                return self._call_local_llm(system_prompt, user_prompt)
            else:
                return self._fallback_response()
                
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return "I encountered an error while generating a response. Please check your LLM configuration."
    
    def _call_openai(self, system_prompt: str, user_prompt: str) -> str:
        """Call OpenAI API."""
        try:
            import openai
            
            if not settings.OPENAI_API_KEY:
                return "OpenAI API key not configured. Please set OPENAI_API_KEY in your environment."
            
            client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
            
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
            
        except ImportError:
            return "OpenAI library not installed. Please install: pip install openai"
        except Exception as e:
            logger.error(f"OpenAI API call failed: {e}")
            return f"OpenAI API error: {str(e)}"
    
    def _call_anthropic(self, system_prompt: str, user_prompt: str) -> str:
        """Call Anthropic Claude API."""
        try:
            import anthropic
            
            if not settings.ANTHROPIC_API_KEY:
                return "Anthropic API key not configured. Please set ANTHROPIC_API_KEY in your environment."
            
            client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
            
            response = client.messages.create(
                model="claude-3-sonnet-20240229",
                max_tokens=1000,
                temperature=0.1,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_prompt}
                ]
            )
            
            return response.content[0].text
            
        except ImportError:
            return "Anthropic library not installed. Please install: pip install anthropic"
        except Exception as e:
            logger.error(f"Anthropic API call failed: {e}")
            return f"Anthropic API error: {str(e)}"
    
    def _call_local_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Call local LLM endpoint."""
        try:
            import httpx
            
            if not settings.LOCAL_LLM_URL:
                return "Local LLM URL not configured. Please set LOCAL_LLM_URL in your environment."
            
            # Assuming OpenAI-compatible API
            payload = {
                "model": "local",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": 0.1,
                "max_tokens": 1000
            }
            
            with httpx.Client() as client:
                response = client.post(
                    f"{settings.LOCAL_LLM_URL}/v1/chat/completions",
                    json=payload,
                    timeout=30.0
                )
                response.raise_for_status()
                
                result = response.json()
                return result["choices"][0]["message"]["content"]
                
        except Exception as e:
            logger.error(f"Local LLM call failed: {e}")
            return f"Local LLM error: {str(e)}"
    
    def _fallback_response(self) -> str:
        """Provide fallback response when no LLM is configured."""
        return """No LLM provider configured. To enable AI responses, please configure one of the following:

1. OpenAI: Set OPENAI_API_KEY environment variable
2. Anthropic: Set ANTHROPIC_API_KEY environment variable  
3. Local LLM: Set LOCAL_LLM_URL environment variable

For now, you can use the search functionality to find relevant documents."""
    
    def clear_conversation(self):
        """Clear conversation history."""
        self.conversation_history = []
    
    def get_conversation_history(self) -> List[ChatMessage]:
        """Get conversation history."""
        return self.conversation_history.copy()
    
    def set_parameters(
        self, 
        max_context_chunks: Optional[int] = None,
        min_relevance_score: Optional[float] = None
    ):
        """Update chatbot parameters."""
        if max_context_chunks is not None:
            self.max_context_chunks = max_context_chunks
        if min_relevance_score is not None:
            self.min_relevance_score = min_relevance_score

# Global chatbot instance
rag_chatbot = RAGChatbot()
