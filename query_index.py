"""
Query and retrieval testing script.
Tests the built vector index with sample queries.
"""

import argparse
from pathlib import Path
import logging
import json
from typing import List, Dict, Any
import sys

sys.path.append(str(Path(__file__).parent))

from src.indexing import VectorStore, EmbeddingModel, RerankerModel, HierarchicalRetriever

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class QueryTester:
    """Test retrieval system with queries."""
    
    def __init__(
        self,
        vector_store_path: str = "vector_store",
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        use_reranking: bool = True,
        reranker_model: str = "BAAI/bge-reranker-large"
    ):
        """
        Initialize query tester.
        
        Args:
            vector_store_path: Path to saved vector store
            embedding_model: Embedding model name
            use_reranking: Whether to use reranking
            reranker_model: Reranker model name
        """
        logger.info("Loading vector store...")
        self.vector_store = VectorStore.load(vector_store_path)
        
        logger.info("Loading embedding model...")
        self.embedding_model = EmbeddingModel(embedding_model)
        
        self.reranker = None
        if use_reranking:
            try:
                logger.info("Loading reranker model...")
                self.reranker = RerankerModel(reranker_model)
            except Exception as e:
                logger.warning(f"Failed to load reranker: {e}")
        
        self.retriever = HierarchicalRetriever(
            self.vector_store,
            self.embedding_model,
            self.reranker
        )
        
        logger.info("Query tester initialized successfully!")
    
    def query(
        self,
        query_text: str,
        top_k: int = 5,
        retrieval_level: str = "grandchild",
        include_parent: bool = True,
        use_reranking: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Execute a query and return results.
        
        Args:
            query_text: Query string
            top_k: Number of results
            retrieval_level: Chunk level to retrieve
            include_parent: Include parent context
            use_reranking: Use reranking
            
        Returns:
            List of results
        """
        logger.info(f"\nQuery: '{query_text}'")
        logger.info(f"Parameters: top_k={top_k}, level={retrieval_level}, "
                   f"parent={include_parent}, rerank={use_reranking}")
        
        results = self.retriever.retrieve(
            query_text,
            top_k=top_k,
            retrieval_level=retrieval_level,
            include_parent_context=include_parent,
            use_reranking=use_reranking and self.reranker is not None,
            rerank_top_k=20
        )
        
        return results
    
    def print_results(self, results: List[Dict[str, Any]], detailed: bool = False):
        """
        Print query results in a readable format.
        
        Args:
            results: List of result dictionaries
            detailed: Whether to print full details
        """
        logger.info(f"\nFound {len(results)} results:")
        logger.info("=" * 80)
        
        for i, result in enumerate(results, 1):
            logger.info(f"\n[Result {i}]")
            logger.info(f"Score: {result.get('similarity_score', 0):.4f}")
            
            if 'rerank_score' in result:
                logger.info(f"Rerank Score: {result.get('rerank_score', 0):.4f}")
            
            metadata = result.get('metadata', {})
            logger.info(f"Source: {metadata.get('source_document', 'N/A')}")
            logger.info(f"Subject: {metadata.get('subject', 'N/A')}")
            logger.info(f"Difficulty: {metadata.get('difficulty', 'N/A')}")
            logger.info(f"Chunk Type: {result.get('chunk_type', 'N/A')}")
            logger.info(f"Granularity: {metadata.get('granularity', 'N/A')}")
            
            # Show text preview
            text = result.get('text', '')
            preview_length = 300 if not detailed else len(text)
            text_preview = text[:preview_length]
            if len(text) > preview_length:
                text_preview += "..."
            
            logger.info(f"\nText:\n{text_preview}")
            
            # Show parent context if available
            if detailed and 'parent_context' in result:
                parent_text = result['parent_context']
                parent_preview = parent_text[:200] + "..." if len(parent_text) > 200 else parent_text
                logger.info(f"\nParent Context:\n{parent_preview}")
            
            logger.info("-" * 80)
    
    def run_test_queries(self, detailed: bool = False):
        """Run a set of predefined test queries."""
        test_queries = [
            "What causes climate change?",
            "Explain the greenhouse effect",
            "How do hurricanes form?",
            "What is the difference between weather and climate?",
            "Describe atmospheric pressure and wind",
            "What are the layers of the atmosphere?",
            "Explain El Niño and La Niña",
            "What is the Köppen classification system?",
            "How do thunderstorms develop?",
            "What are the natural causes of climate change?"
        ]
        
        logger.info("\n" + "=" * 80)
        logger.info("RUNNING TEST QUERIES")
        logger.info("=" * 80)
        
        for query in test_queries:
            results = self.query(query, top_k=3, use_reranking=True)
            self.print_results(results, detailed=detailed)
            logger.info("\n" + "=" * 80 + "\n")
    
    def interactive_mode(self):
        """Run in interactive mode for manual testing."""
        logger.info("\n" + "=" * 80)
        logger.info("INTERACTIVE QUERY MODE")
        logger.info("=" * 80)
        logger.info("Enter your queries (type 'quit' or 'exit' to stop)")
        logger.info("Commands:")
        logger.info("  - query <text>: Search for text")
        logger.info("  - top_k <n>: Set number of results (default: 5)")
        logger.info("  - detailed: Toggle detailed output")
        logger.info("  - quit/exit: Exit interactive mode")
        logger.info("=" * 80 + "\n")
        
        top_k = 5
        detailed = False
        
        while True:
            try:
                user_input = input("\nQuery> ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['quit', 'exit']:
                    logger.info("Exiting interactive mode.")
                    break
                
                if user_input.lower().startswith('top_k '):
                    try:
                        top_k = int(user_input.split()[1])
                        logger.info(f"Set top_k to {top_k}")
                    except (ValueError, IndexError):
                        logger.error("Invalid top_k value. Use: top_k <number>")
                    continue
                
                if user_input.lower() == 'detailed':
                    detailed = not detailed
                    logger.info(f"Detailed output: {detailed}")
                    continue
                
                # Execute query
                results = self.query(user_input, top_k=top_k)
                self.print_results(results, detailed=detailed)
                
            except KeyboardInterrupt:
                logger.info("\nExiting interactive mode.")
                break
            except Exception as e:
                logger.error(f"Error processing query: {e}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Query the RAG vector store"
    )
    parser.add_argument(
        '--vector-store',
        type=str,
        default='vector_store',
        help='Path to vector store directory (default: vector_store)'
    )
    parser.add_argument(
        '--embedding-model',
        type=str,
        default='BAAI/bge-large-en-v1.5',
        help='Embedding model name (default: BAAI/bge-large-en-v1.5)'
    )
    parser.add_argument(
        '--no-reranking',
        action='store_true',
        help='Disable reranking'
    )
    parser.add_argument(
        '--query',
        type=str,
        help='Single query to execute'
    )
    parser.add_argument(
        '--test',
        action='store_true',
        help='Run predefined test queries'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )
    parser.add_argument(
        '--detailed',
        action='store_true',
        help='Show detailed output'
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='Number of results to return (default: 5)'
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize tester
        tester = QueryTester(
            vector_store_path=args.vector_store,
            embedding_model=args.embedding_model,
            use_reranking=not args.no_reranking
        )
        
        # Execute based on mode
        if args.interactive:
            tester.interactive_mode()
        elif args.test:
            tester.run_test_queries(detailed=args.detailed)
        elif args.query:
            results = tester.query(args.query, top_k=args.top_k)
            tester.print_results(results, detailed=args.detailed)
        else:
            # Default: interactive mode
            logger.info("No mode specified. Starting interactive mode...")
            tester.interactive_mode()
    
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
