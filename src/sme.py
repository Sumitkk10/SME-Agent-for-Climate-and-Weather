"""
Step D: Core SME (Subject Matter Expert) Capabilities

This module implements the core SME functionality for the K-12 Climate & Weather Agent.
Key capabilities:
- Domain-specific query understanding
- K-12 appropriate explanations with difficulty-aware responses
- Citation of sources from retrieved documents
- Clear, educational response generation
"""

import logging
from typing import List, Dict, Any, Optional, TYPE_CHECKING
from dataclasses import dataclass

if TYPE_CHECKING:
    from src.query_classifier import LLMQueryClassifier, ClassificationResult

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SMEResponse:
    """Response from the SME with source citations."""
    
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    difficulty_level: str
    metadata: Dict[str, Any]
    
    def __str__(self) -> str:
        """Format response for display."""
        response = f"\n{self.answer}\n"
        
        if self.sources:
            response += "\n📚 Sources:\n"
            for i, source in enumerate(self.sources, 1):
                source_name = source.get('source', 'Unknown')
                difficulty = source.get('difficulty', 'N/A')
                response += f"  {i}. {source_name} (Level: {difficulty})\n"
        
        response += f"\n💡 Difficulty: {self.difficulty_level}\n"
        response += f"✓ Confidence: {self.confidence:.2%}\n"
        
        return response


class QueryAnalyzer:
    """
    Analyzes user queries to understand intent and difficulty level.
    """

    DEFAULT_DIFFICULTY_INDICATORS = {
        'basic': ['what is', 'define', 'explain simply', 'for kids', 'basic', 'simple'],
        'intermediate': ['how does', 'why does', 'what causes', 'describe', 'explain'],
        'advanced': ['analyze', 'evaluate', 'compare', 'assess', 'complex', 'detailed']
    }

    DEFAULT_DOMAIN_KEYWORDS = {
        'weather': ['weather', 'rain', 'snow', 'wind', 'temperature', 'storm', 'hurricane', 'tornado'],
        'climate': ['climate', 'global warming', 'greenhouse', 'carbon dioxide', 'climate change'],
        'atmosphere': ['atmosphere', 'air pressure', 'humidity', 'precipitation', 'evaporation'],
        'systems': ['jet stream', 'ocean current', 'el nino', 'la nina', 'monsoon', 'front']
    }

    def __init__(self, query_classifier: Optional["LLMQueryClassifier"] = None):
        self.query_classifier = query_classifier
        self.difficulty_indicators = self.DEFAULT_DIFFICULTY_INDICATORS.copy()
        self.domain_keywords = self.DEFAULT_DOMAIN_KEYWORDS.copy()

    def analyze_query(self, query: str) -> Dict[str, Any]:
        """
        Analyze query to extract intent, difficulty, and domain focus.
        """
        query_lower = query.lower()
        classification = self._classify_with_llm(query)
        
        if classification:
            difficulty = classification.difficulty
            domain_focus = classification.domains or ['general']
            query_type = self._map_intent_to_query_type(classification.intent)
        else:
            difficulty = self._determine_difficulty(query_lower)
            domain_focus = self._identify_domain(query_lower)
            query_type = self._detect_query_type(query_lower)
        
        analysis = {
            'original_query': query,
            'difficulty': difficulty,
            'domain_focus': domain_focus,
            'query_type': query_type,
            'is_definition': any(term in query_lower for term in ['what is', 'define', 'meaning of']),
            'is_explanation': any(term in query_lower for term in ['how', 'why', 'explain']),
            'is_comparison': any(term in query_lower for term in ['difference', 'compare', 'versus', 'vs']),
        }
        
        if classification:
            analysis['classification'] = classification.to_dict()
        
        logger.debug(f"Query analysis: {analysis}")
        return analysis
    
    def _classify_with_llm(self, query: str) -> Optional["ClassificationResult"]:
        if not self.query_classifier:
            return None
        
        try:
            return self.query_classifier.classify(query)
        except Exception as exc:
            logger.warning(f"Query classification failed: {exc}")
            return None
    
    def _determine_difficulty(self, query: str) -> str:
        """Determine appropriate difficulty level for the query."""
        for level, indicators in self.difficulty_indicators.items():
            if any(indicator in query for indicator in indicators):
                return level
        
        # Default to intermediate for K-12
        return 'intermediate'
    
    def _identify_domain(self, query: str) -> List[str]:
        """Identify relevant domain areas."""
        domains = []
        for domain, keywords in self.domain_keywords.items():
            if any(keyword in query for keyword in keywords):
                domains.append(domain)
        
        return domains if domains else ['general']
    
    def _detect_query_type(self, query: str) -> str:
        """Detect the type of question being asked."""
        if query.startswith('what'):
            return 'definition'
        elif query.startswith('how'):
            return 'process'
        elif query.startswith('why'):
            return 'causation'
        elif query.startswith('when'):
            return 'temporal'
        elif query.startswith('where'):
            return 'spatial'
        else:
            return 'general'
    
    def _map_intent_to_query_type(self, intent: str) -> str:
        mapping = {
            'factual': 'definition',
            'explanatory': 'process',
            'procedural': 'process',
            'comparative': 'comparison',
            'conversational': 'general',
            'clarification': 'general',
            'out_of_domain': 'general'
        }
        return mapping.get(intent, 'general')


class ResponseFormatter:
    """
    Formats responses appropriately for K-12 education level.
    """
    
    GRADE_LEVELS = {
        'K1-5': {'name': 'Primary School', 'complexity': 'very basic'},
        'K6-8': {'name': 'Middle School', 'complexity': 'basic'},
        'K9-10': {'name': 'Early High School', 'complexity': 'intermediate'},
        'K11-12': {'name': 'Upper High School', 'complexity': 'advanced'},
        'undergraduate': {'name': 'College Level', 'complexity': 'advanced'},
        'adv': {'name': 'Advanced', 'complexity': 'advanced'}
    }
    
    def __init__(self):
        """Initialize response formatter."""
        self.max_answer_length = {
            'basic': 300,
            'intermediate': 600,
            'advanced': 1000
        }
    
    def format_response(
        self,
        retrieved_chunks: List[Dict[str, Any]],
        query_analysis: Dict[str, Any],
        target_difficulty: Optional[str] = None
    ) -> SMEResponse:
        """
        Format response based on retrieved information and query analysis.
        
        Args:
            retrieved_chunks: Retrieved document chunks with metadata
            query_analysis: Analysis of the user's query
            target_difficulty: Optional override for difficulty level
            
        Returns:
            Formatted SME response
        """
        if not retrieved_chunks:
            return self._create_no_information_response(query_analysis)
        
        # Determine target difficulty
        difficulty = target_difficulty or query_analysis.get('difficulty', 'intermediate')
        
        # Filter and select most relevant chunks for target difficulty
        relevant_chunks = self._select_appropriate_chunks(retrieved_chunks, difficulty)
        
        # Synthesize answer from chunks
        answer = self._synthesize_answer(relevant_chunks, query_analysis, difficulty)
        
        # Extract sources
        sources = self._extract_sources(relevant_chunks)
        
        # Calculate confidence based on retrieval scores
        confidence = self._calculate_confidence(relevant_chunks)
        
        return SMEResponse(
            answer=answer,
            sources=sources,
            confidence=confidence,
            difficulty_level=difficulty,
            metadata={
                'num_chunks_used': len(relevant_chunks),
                'query_type': query_analysis.get('query_type'),
                'domain_focus': query_analysis.get('domain_focus')
            }
        )
    
    def _select_appropriate_chunks(
        self,
        chunks: List[Dict[str, Any]],
        target_difficulty: str
    ) -> List[Dict[str, Any]]:
        """
        Select chunks appropriate for the target difficulty level.
        Prioritizes chunks matching the difficulty level but includes others if needed.
        """
        # Separate by difficulty match
        matching = []
        other = []
        
        for chunk in chunks:
            chunk_difficulty = chunk.get('metadata', {}).get('difficulty', '')
            
            # Map chunk difficulty to our complexity levels
            chunk_complexity = self._map_to_complexity(chunk_difficulty)
            target_complexity = self._get_complexity(target_difficulty)
            
            if chunk_complexity == target_complexity:
                matching.append(chunk)
            else:
                other.append(chunk)
        
        # Prefer matching difficulty, but include others if we don't have enough
        selected = matching[:3]  # Top 3 matching
        if len(selected) < 2 and other:
            selected.extend(other[:2 - len(selected)])
        
        return selected if selected else chunks[:3]
    
    def _map_to_complexity(self, difficulty: str) -> str:
        """Map specific difficulty levels to complexity categories."""
        if difficulty in self.GRADE_LEVELS:
            return self.GRADE_LEVELS[difficulty]['complexity']
        return 'intermediate'
    
    def _get_complexity(self, difficulty: str) -> str:
        """Get complexity level."""
        complexity_map = {
            'basic': 'basic',
            'intermediate': 'intermediate',
            'advanced': 'advanced'
        }
        return complexity_map.get(difficulty, 'intermediate')
    
    def _synthesize_answer(
        self,
        chunks: List[Dict[str, Any]],
        query_analysis: Dict[str, Any],
        difficulty: str
    ) -> str:
        """
        Synthesize a coherent answer from multiple chunks.
        Note: This is a simple extraction-based approach.
        In Step E, we'll integrate with LLM for better synthesis.
        """
        if not chunks:
            return "I couldn't find specific information to answer your question."
        
        # For now, combine the most relevant chunks
        # Later this will be replaced with LLM-generated synthesis
        
        answer_parts = []
        query_type = query_analysis.get('query_type', 'general')
        
        # Add context-appropriate introduction
        intro = self._get_intro_for_type(query_type, difficulty)
        if intro:
            answer_parts.append(intro)
        
        # Extract and combine relevant text
        for i, chunk in enumerate(chunks[:3], 1):
            text = chunk.get('text', '').strip()
            if text:
                # Clean and truncate if needed
                max_len = 400 if i == 1 else 200
                if len(text) > max_len:
                    text = text[:max_len] + "..."
                answer_parts.append(text)
        
        answer = "\n\n".join(answer_parts)
        
        # Add difficulty-appropriate conclusion
        conclusion = self._get_conclusion_for_difficulty(difficulty)
        if conclusion:
            answer += f"\n\n{conclusion}"
        
        return answer
    
    def _get_intro_for_type(self, query_type: str, difficulty: str) -> str:
        """Get appropriate introduction based on query type."""
        if difficulty == 'basic':
            intros = {
                'definition': "Let me explain what this means:",
                'process': "Here's how this works:",
                'causation': "This happens because:"
            }
        else:
            intros = {
                'definition': "Based on scientific sources:",
                'process': "The mechanism involves:",
                'causation': "This occurs due to:"
            }
        
        return intros.get(query_type, "")
    
    def _get_conclusion_for_difficulty(self, difficulty: str) -> str:
        """Get appropriate conclusion."""
        if difficulty == 'basic':
            return "💡 Remember: This is a simplified explanation suitable for learning the basics!"
        elif difficulty == 'intermediate':
            return "📖 For more details, check the sources listed below."
        else:
            return ""
    
    def _extract_sources(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract unique sources from chunks."""
        sources = []
        seen_sources = set()
        
        for chunk in chunks:
            metadata = chunk.get('metadata', {})
            source = metadata.get('source', 'Unknown Source')
            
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
        """Calculate confidence score based on retrieval quality."""
        if not chunks:
            return 0.0
        
        # Use scores if available
        scores = [chunk.get('score', 0.5) for chunk in chunks]
        if scores:
            # Weighted average: first result weighted more
            weights = [0.5, 0.3, 0.2]
            weighted_score = sum(s * w for s, w in zip(scores[:3], weights)) / sum(weights[:len(scores)])
            return min(weighted_score, 1.0)
        
        return 0.7  # Default moderate confidence
    
    def _create_no_information_response(self, query_analysis: Dict[str, Any]) -> SMEResponse:
        """Create response when no information is found."""
        return SMEResponse(
            answer="I couldn't find specific information in my knowledge base to answer this question. "
                   "This might be because the question is outside my domain of climate and weather, "
                   "or the specific information isn't in my current document collection.",
            sources=[],
            confidence=0.0,
            difficulty_level=query_analysis.get('difficulty', 'intermediate'),
            metadata={'query_type': query_analysis.get('query_type')}
        )


class SMEAgent:
    """
    Core SME Agent for K-12 Climate & Weather education.
    Combines query analysis, retrieval, and response formatting.
    """
    
    def __init__(self, retriever, query_classifier: Optional["LLMQueryClassifier"] = None):
        """
        Initialize SME Agent.
        
        Args:
            retriever: HierarchicalRetriever instance from indexing module
        """
        self.retriever = retriever
        self.query_classifier = query_classifier
        self.query_analyzer = QueryAnalyzer(query_classifier=query_classifier)
        self.response_formatter = ResponseFormatter()
        
        logger.info("SME Agent initialized")
    
    def answer_question(
        self,
        query: str,
        target_difficulty: Optional[str] = None,
        top_k: int = 5,
        include_parent_context: bool = True
    ) -> SMEResponse:
        """
        Answer a question with domain expertise.
        
        Args:
            query: User's question
            target_difficulty: Optional difficulty level ('basic', 'intermediate', 'advanced')
            top_k: Number of chunks to retrieve
            include_parent_context: Whether to include parent context in retrieval
            
        Returns:
            SMEResponse with answer and citations
        """
        logger.info(f"Processing query: {query}")
        
        # Analyze query
        query_analysis = self.query_analyzer.analyze_query(query)
        logger.debug(f"Query analysis: {query_analysis}")
        
        # Retrieve relevant information
        try:
            retrieved_chunks = self.retriever.retrieve(
                query=query,
                top_k=top_k,
                chunk_type='grandchild',  # Use precise chunks
                include_parent_context=include_parent_context
            )
            logger.info(f"Retrieved {len(retrieved_chunks)} chunks")
        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            retrieved_chunks = []
        
        # Format response
        response = self.response_formatter.format_response(
            retrieved_chunks=retrieved_chunks,
            query_analysis=query_analysis,
            target_difficulty=target_difficulty
        )
        
        logger.info(f"Generated response with confidence: {response.confidence:.2%}")
        return response
    
    def get_domain_info(self, topic: str) -> Dict[str, Any]:
        """
        Get general information about a domain topic.
        
        Args:
            topic: Topic to get information about
            
        Returns:
            Dictionary with topic information
        """
        query = f"What is {topic}?"
        response = self.answer_question(query, target_difficulty='basic', top_k=3)
        
        return {
            'topic': topic,
            'answer': response.answer,
            'sources': response.sources,
            'confidence': response.confidence
        }


# Demo and testing
if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    # Add parent directory to path
    sys.path.append(str(Path(__file__).parent.parent))
    
    from src.indexing import HierarchicalRetriever, VectorStore
    
    # Test with mock data
    print("=" * 80)
    print("Testing SME Agent Components")
    print("=" * 80)
    
    # Test Query Analyzer
    print("\n1. Testing Query Analyzer:")
    analyzer = QueryAnalyzer()
    
    test_queries = [
        "What is climate change?",
        "How does the greenhouse effect work?",
        "Why do hurricanes form?",
        "Explain the difference between weather and climate"
    ]
    
    for query in test_queries:
        analysis = analyzer.analyze_query(query)
        print(f"\nQuery: {query}")
        print(f"  Difficulty: {analysis['difficulty']}")
        print(f"  Domain: {analysis['domain_focus']}")
        print(f"  Type: {analysis['query_type']}")
    
    # Test Response Formatter
    print("\n\n2. Testing Response Formatter:")
    formatter = ResponseFormatter()
    
    # Mock retrieved chunk
    mock_chunks = [{
        'text': "Climate change refers to long-term shifts in temperatures and weather patterns. "
                "These shifts may be natural, but since the 1800s, human activities have been "
                "the main driver of climate change, primarily due to the burning of fossil fuels.",
        'score': 0.89,
        'metadata': {
            'source': 'Climate Science Textbook',
            'difficulty': 'K11-12',
            'subject': 'Climate Change'
        }
    }]
    
    mock_analysis = {
        'difficulty': 'intermediate',
        'query_type': 'definition',
        'domain_focus': ['climate']
    }
    
    response = formatter.format_response(mock_chunks, mock_analysis)
    print(response)
    
    print("\n" + "=" * 80)
    print("Note: Full SME Agent testing requires a loaded vector store.")
    print("Run this after building the index with build_index.py")
    print("=" * 80)
