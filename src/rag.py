"""
Step G: RAG (Retrieval-Augmented Generation) Integration

This module integrates the retrieval system (Step C) with LLM generation (Step F)
to create a complete RAG pipeline for the K-12 Climate & Weather SME Agent.

Key features:
- Context formatting for LLM prompts
- Relevance filtering and ranking
- Citation generation with source tracking
- Answer synthesis with retrieved knowledge
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RAGOutput:
    """Output from RAG pipeline."""
    
    answer: str
    sources: List[Dict[str, Any]]
    retrieved_chunks: List[Dict[str, Any]]
    confidence: float
    metadata: Dict[str, Any]
    
    def format_for_display(self) -> str:
        """Format output for user display."""
        output = f"\n{self.answer}\n"
        
        if self.sources:
            output += "\n" + "=" * 60 + "\n"
            output += "📚 Sources:\n"
            for i, source in enumerate(self.sources, 1):
                source_name = source.get('source', 'Unknown')
                difficulty = source.get('difficulty', 'N/A')
                subject = source.get('subject', 'N/A')
                output += f"\n  [{i}] {source_name}\n"
                output += f"      Level: {difficulty} | Subject: {subject}\n"
        
        return output


class ContextFormatter:
    """
    Formats retrieved chunks into context for LLM prompts.
    """
    
    def __init__(self, max_context_length: int = 20000):
        """
        Initialize context formatter.
        
        Args:
            max_context_length: Maximum characters for context
        """
        self.max_context_length = max_context_length
    
    def format_context(
        self,
        chunks: List[Dict[str, Any]],
        include_metadata: bool = True,
        include_source_labels: bool = True
    ) -> str:
        """
        Format retrieved chunks into context string.
        
        Args:
            chunks: Retrieved chunks with metadata
            include_metadata: Whether to include metadata in context
            include_source_labels: Whether to label sources
            
        Returns:
            Formatted context string
        """
        if not chunks:
            return "No relevant information found in the knowledge base."
        
        context_parts = []
        current_length = 0
        
        for i, chunk in enumerate(chunks, 1):
            # Get chunk text and metadata
            text = chunk.get('text', '').strip()
            metadata = chunk.get('metadata', {})
            
            # Skip if empty
            if not text:
                continue
            
            # Build chunk context
            chunk_context = ""
            
            # Add source label if requested
            if include_source_labels:
                source = metadata.get('source', 'Unknown Source')
                chunk_context += f"[Source {i}: {source}]\n"
            
            # Add metadata if requested
            if include_metadata:
                difficulty = metadata.get('difficulty', 'N/A')
                subject = metadata.get('subject', 'N/A')
                chunk_context += f"(Level: {difficulty}, Subject: {subject})\n"
            
            # Add text
            chunk_context += text + "\n\n"
            
            # Check length limit
            if current_length + len(chunk_context) > self.max_context_length:
                logger.warning(f"Context length limit reached. Including {i-1} of {len(chunks)} chunks.")
                break
            
            context_parts.append(chunk_context)
            current_length += len(chunk_context)
        
        return "".join(context_parts).strip()
    
    def format_hierarchical_context(
        self,
        chunks: List[Dict[str, Any]],
        include_parent: bool = True
    ) -> str:
        """
        Format context with hierarchical structure.
        
        Args:
            chunks: Retrieved chunks (should be grandchildren)
            include_parent: Whether to include parent context
            
        Returns:
            Formatted hierarchical context
        """
        context_parts = []
        current_length = 0
        
        for i, chunk in enumerate(chunks, 1):
            text = chunk.get('text', '').strip()
            metadata = chunk.get('metadata', {})
            
            if not text:
                continue
            
            # Start with precise match
            chunk_context = f"[Precise Match {i}]\n{text}\n"
            
            # Add parent context if available and requested
            if include_parent and 'parent_context' in chunk:
                parent_text = chunk['parent_context'][:500]  # Limit parent length
                chunk_context += f"\n[Broader Context]\n{parent_text}...\n"
            
            chunk_context += "\n"
            
            # Check length
            if current_length + len(chunk_context) > self.max_context_length:
                break
            
            context_parts.append(chunk_context)
            current_length += len(chunk_context)
        
        return "".join(context_parts).strip()


class RelevanceFilter:
    """
    Filters and ranks retrieved chunks by relevance.
    """
    
    def __init__(
        self,
        min_score: float = 0.3,
        diversity_threshold: float = 0.85
    ):
        """
        Initialize relevance filter.
        
        Args:
            min_score: Minimum relevance score threshold
            diversity_threshold: Similarity threshold for diversity filtering
        """
        self.min_score = min_score
        self.diversity_threshold = diversity_threshold
    
    def filter_by_score(
        self,
        chunks: List[Dict[str, Any]],
        min_score: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Filter chunks by relevance score.
        
        Args:
            chunks: Retrieved chunks with scores
            min_score: Optional override for minimum score
            
        Returns:
            Filtered chunks
        """
        threshold = min_score if min_score is not None else self.min_score
        
        filtered = [
            chunk for chunk in chunks
            if chunk.get('score', 0) >= threshold
        ]
        
        logger.debug(f"Filtered {len(chunks)} chunks to {len(filtered)} above threshold {threshold}")
        return filtered
    
    def deduplicate_chunks(
        self,
        chunks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Remove duplicate or highly similar chunks.
        
        Args:
            chunks: List of chunks
            
        Returns:
            Deduplicated chunks
        """
        if not chunks:
            return []
        
        unique_chunks = []
        seen_texts = set()
        
        for chunk in chunks:
            text = chunk.get('text', '')
            
            # Simple deduplication by exact match
            text_key = text[:200]  # Use first 200 chars as key
            if text_key not in seen_texts:
                seen_texts.add(text_key)
                unique_chunks.append(chunk)
        
        logger.debug(f"Deduplicated {len(chunks)} chunks to {len(unique_chunks)}")
        return unique_chunks
    
    def rank_by_difficulty(
        self,
        chunks: List[Dict[str, Any]],
        target_difficulty: str
    ) -> List[Dict[str, Any]]:
        """
        Rerank chunks by difficulty level match.
        
        Args:
            chunks: Chunks to rank
            target_difficulty: Target difficulty level
            
        Returns:
            Reranked chunks
        """
        # Difficulty level mapping
        difficulty_order = {
            'K6-8': 1,
            'K9-10': 2,
            'K11-12': 3,
            'undergraduate': 4,
            'adv': 5
        }
        
        target_level = difficulty_order.get(target_difficulty, 2)
        
        # Score each chunk by difficulty match
        def difficulty_score(chunk):
            chunk_diff = chunk.get('metadata', {}).get('difficulty', 'K9-10')
            chunk_level = difficulty_order.get(chunk_diff, 2)
            
            # Prefer exact match, then lower levels
            if chunk_level == target_level:
                return 3
            elif chunk_level < target_level:
                return 2
            else:
                return 1
        
        # Sort by difficulty score (descending) then by retrieval score
        ranked = sorted(
            chunks,
            key=lambda c: (difficulty_score(c), c.get('score', 0)),
            reverse=True
        )
        
        return ranked


class RAGPipeline:
    """
    Complete RAG pipeline combining retrieval and generation.
    """
    
    def __init__(
        self,
        retriever,
        llm,
        context_formatter: Optional[ContextFormatter] = None,
        relevance_filter: Optional[RelevanceFilter] = None
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            retriever: HierarchicalRetriever instance
            llm: LLM instance from llm module
            context_formatter: Optional custom context formatter
            relevance_filter: Optional custom relevance filter
        """
        self.retriever = retriever
        self.llm = llm
        self.context_formatter = context_formatter or ContextFormatter()
        self.relevance_filter = relevance_filter or RelevanceFilter()
        
        logger.info("RAG Pipeline initialized")
    
    def generate_answer(
        self,
        query: str,
        difficulty_level: str = "intermediate",
        top_k: int = 5,
        min_relevance: float = 0.3,
        include_parent_context: bool = True,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[str] = None,
        metadata_filters: Optional[Dict[str, Any]] = None
    ) -> RAGOutput:
        """
        Generate answer using RAG pipeline.
        
        Args:
            query: User's question
            difficulty_level: Target difficulty level
            top_k: Number of chunks to retrieve
            min_relevance: Minimum relevance score
            include_parent_context: Whether to include parent context
            system_prompt: Optional system prompt override
            
        Returns:
            RAGOutput with answer and metadata
        """
        logger.info(f"RAG query: {query}")
        
        # Step 1: Retrieve relevant chunks
        try:
            retrieved_chunks = self.retriever.retrieve(
                query=query,
                top_k=top_k,
                retrieval_level='grandchild',
                include_parent_context=include_parent_context,
                metadata_filters=metadata_filters
            )
            logger.info(f"Retrieved {len(retrieved_chunks)} chunks")
        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            retrieved_chunks = []
        
        # Step 2: Filter and rank chunks
        if retrieved_chunks:
            # Filter by score
            filtered_chunks = self.relevance_filter.filter_by_score(
                retrieved_chunks,
                min_score=min_relevance
            )
            
            # Deduplicate
            filtered_chunks = self.relevance_filter.deduplicate_chunks(filtered_chunks)
            
            # Rank by difficulty if specified
            if difficulty_level:
                filtered_chunks = self.relevance_filter.rank_by_difficulty(
                    filtered_chunks,
                    target_difficulty=difficulty_level
                )
            
            # Take top chunks after filtering/ranking
            final_chunks = filtered_chunks[:5]
        else:
            final_chunks = []
        
        # Step 3: Format context for LLM
        if final_chunks:
            context = self.context_formatter.format_context(
                final_chunks,
                include_metadata=True,
                include_source_labels=True
            )
        else:
            context = "No relevant information found in the knowledge base."
        
        # Step 4: Generate answer with LLM
        try:
            # Import prompt template
            from src.llm import PromptTemplate
            
            # Use system prompt if not provided
            if not system_prompt:
                system_prompt = PromptTemplate.SYSTEM_PROMPT
            
            # Format prompt with conversation history if available
            prompt = PromptTemplate.format_rag_prompt(
                question=query,
                context=context,
                difficulty_level=difficulty_level,
                conversation_history=conversation_history
            )
            
            # Generate
            logger.info("Generating LLM response...")
            llm_response = self.llm.generate(prompt, system_prompt=system_prompt)
            answer = llm_response.content
            
            logger.info(f"Generated answer ({len(answer)} chars)")
            
        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            # Fallback to extraction-based answer
            if final_chunks:
                answer = "Based on the available information:\n\n"
                answer += final_chunks[0].get('text', 'No information available.')
            else:
                answer = "I couldn't find relevant information to answer this question."
        
        # Step 5: Extract sources
        sources = self._extract_sources(final_chunks)
        
        # Step 6: Calculate confidence
        confidence = self._calculate_confidence(final_chunks)
        
        return RAGOutput(
            answer=answer,
            sources=sources,
            retrieved_chunks=final_chunks,
            confidence=confidence,
            metadata={
                'query': query,
                'difficulty_level': difficulty_level,
                'num_chunks_retrieved': len(retrieved_chunks),
                'num_chunks_used': len(final_chunks),
                'llm_model': self.llm.config.model_name if hasattr(self.llm, 'config') else 'unknown'
            }
        )
    
    def _extract_sources(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract unique sources from chunks."""
        sources = []
        seen_sources = set()
        
        for chunk in chunks:
            metadata = chunk.get('metadata', {})
            source = metadata.get('source', 'Unknown')
            
            if source not in seen_sources:
                seen_sources.add(source)
                sources.append({
                    'source': source,
                    'difficulty': metadata.get('difficulty', 'N/A'),
                    'subject': metadata.get('subject', 'N/A'),
                    'file_path': metadata.get('file_path', '')
                })
        
        return sources
    
    def _calculate_confidence(self, chunks: List[Dict[str, Any]]) -> float:
        """Calculate confidence score."""
        if not chunks:
            return 0.0
        
        scores = [chunk.get('score', 0.5) for chunk in chunks]
        if scores:
            # Weighted average
            weights = [0.5, 0.3, 0.2]
            weighted = sum(s * w for s, w in zip(scores[:3], weights)) / sum(weights[:len(scores)])
            return min(weighted, 1.0)
        
        return 0.5


# Demo and testing
if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    sys.path.append(str(Path(__file__).parent.parent))
    
    print("=" * 80)
    print("Testing RAG Integration Module")
    print("=" * 80)
    
    # Test Context Formatter
    print("\n1. Testing Context Formatter:")
    print("-" * 40)
    
    formatter = ContextFormatter()
    
    mock_chunks = [
        {
            'text': "Climate change refers to long-term shifts in temperatures and weather patterns.",
            'score': 0.92,
            'metadata': {
                'source': 'Climate Science Textbook',
                'difficulty': 'K11-12',
                'subject': 'Climate Change'
            }
        },
        {
            'text': "Greenhouse gases trap heat in the atmosphere, leading to global warming.",
            'score': 0.88,
            'metadata': {
                'source': 'Environmental Science Guide',
                'difficulty': 'K9-10',
                'subject': 'Atmosphere'
            }
        }
    ]
    
    context = formatter.format_context(mock_chunks, include_metadata=True, include_source_labels=True)
    print(context)
    
    # Test Relevance Filter
    print("\n\n2. Testing Relevance Filter:")
    print("-" * 40)
    
    filter_obj = RelevanceFilter(min_score=0.5)
    
    test_chunks = [
        {'text': 'High relevance', 'score': 0.95},
        {'text': 'Medium relevance', 'score': 0.65},
        {'text': 'Low relevance', 'score': 0.35},
        {'text': 'Very low relevance', 'score': 0.15}
    ]
    
    filtered = filter_obj.filter_by_score(test_chunks)
    print(f"Filtered {len(test_chunks)} chunks to {len(filtered)} above threshold 0.5")
    for chunk in filtered:
        print(f"  - Score: {chunk['score']}: {chunk['text']}")
    
    print("\n" + "=" * 80)
    print("RAG Integration Module Ready!")
    print("Combines retrieval (Step C) with generation (Step F)")
    print("=" * 80)
