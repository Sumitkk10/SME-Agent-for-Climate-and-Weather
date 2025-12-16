"""
Main pipeline for processing documents and building the vector index.
Orchestrates Steps B (Chunking) and C (Embedding & Indexing).
"""

import json
import argparse
from pathlib import Path
import logging
from typing import Dict, Any, List
import sys
import os

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.preprocessing import DocumentPreprocessor
from src.chunking import HierarchicalChunker, export_chunks_to_dict
from src.indexing import EmbeddingModel, VectorStore, RerankerModel

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Config:
    """Configuration for the pipeline."""
    
    # Paths
    DATA_DIR = Path(__file__).parent / "data"
    METADATA_FILE = Path(__file__).parent / "metadata.json"
    OUTPUT_DIR = Path(__file__).parent / "vector_store"
    CHUNKS_OUTPUT = Path(__file__).parent / "chunks_output.json"
    
    # Chunking parameters (Step B)
    PARENT_CHUNK_SIZE = 2048  # Large chunks
    CHILD_CHUNK_SIZE = 512     # Medium chunks
    GRANDCHILD_CHUNK_SIZE = 128  # Small chunks
    CHUNK_OVERLAP = 50
    USE_SEMANTIC_CHUNKING = False  # Set to True for semantic chunking (requires model download)
    
    # Embedding parameters (Step C)
    EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"  # State-of-the-art as per implementation strategy
    # Alternative for faster testing: "BAAI/bge-small-en-v1.5"
    
    EMBEDDING_BATCH_SIZE = 32
    INDEX_TYPE = "IndexFlatIP"  # Inner product for cosine similarity
    
    # Reranking parameters (Bonus)
    USE_RERANKING = True
    RERANKER_MODEL = "BAAI/bge-reranker-large"
    # Alternative: "BAAI/bge-reranker-base"
    
    # Processing
    CHUNK_TYPES_TO_INDEX = ["grandchild"]  # Index small chunks for precision


class Pipeline:
    """Main pipeline for document processing and indexing."""
    
    def __init__(self, config: Config = None):
        """
        Initialize the pipeline.
        
        Args:
            config: Configuration object
        """
        self.config = config or Config()
        self.preprocessor = DocumentPreprocessor()
        self.chunker = None
        self.embedding_model = None
        self.reranker = None
        self.vector_store = None
    
    def load_metadata(self) -> Dict[str, Any]:
        """Load metadata from metadata.json."""
        logger.info(f"Loading metadata from {self.config.METADATA_FILE}")
        
        if not self.config.METADATA_FILE.exists():
            logger.warning(f"Metadata file not found: {self.config.METADATA_FILE}")
            return {}
        
        with open(self.config.METADATA_FILE, 'r') as f:
            metadata = json.load(f)
        
        logger.info(f"Loaded metadata for {len(metadata)} documents")
        return metadata
    
    def step_a_load_documents(self, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Step A: Load and preprocess documents.
        
        Args:
            metadata: Metadata dictionary
            
        Returns:
            List of processed documents
        """
        logger.info("=" * 80)
        logger.info("STEP A: Document Collection & Preprocessing")
        logger.info("=" * 80)
        
        if not self.config.DATA_DIR.exists():
            logger.error(f"Data directory not found: {self.config.DATA_DIR}")
            return []
        
        documents = self.preprocessor.process_directory(
            str(self.config.DATA_DIR),
            metadata
        )
        
        successful_docs = [d for d in documents if d['success']]
        logger.info(f"Successfully loaded {len(successful_docs)}/{len(documents)} documents")
        
        return successful_docs
    
    def step_b_chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Step B: Hierarchical chunking with parent-child relationships.
        
        Args:
            documents: List of preprocessed documents
            
        Returns:
            List of chunks as dictionaries
        """
        logger.info("=" * 80)
        logger.info("STEP B: Hierarchical Document Chunking")
        logger.info("=" * 80)
        logger.info(f"Configuration:")
        logger.info(f"  - Parent chunk size: {self.config.PARENT_CHUNK_SIZE} tokens")
        logger.info(f"  - Child chunk size: {self.config.CHILD_CHUNK_SIZE} tokens")
        logger.info(f"  - Grandchild chunk size: {self.config.GRANDCHILD_CHUNK_SIZE} tokens")
        logger.info(f"  - Chunk overlap: {self.config.CHUNK_OVERLAP} tokens")
        logger.info(f"  - Semantic chunking: {self.config.USE_SEMANTIC_CHUNKING}")
        
        # Initialize chunker
        self.chunker = HierarchicalChunker(
            parent_chunk_size=self.config.PARENT_CHUNK_SIZE,
            child_chunk_size=self.config.CHILD_CHUNK_SIZE,
            grandchild_chunk_size=self.config.GRANDCHILD_CHUNK_SIZE,
            chunk_overlap=self.config.CHUNK_OVERLAP,
            use_semantic_chunking=self.config.USE_SEMANTIC_CHUNKING,
        )
        
        # Chunk all documents
        chunks = self.chunker.chunk_documents_batch(documents)
        
        # Convert to dictionaries
        chunk_dicts = export_chunks_to_dict(chunks)
        
        # Save chunks to file for inspection
        logger.info(f"Saving chunks to {self.config.CHUNKS_OUTPUT}")
        with open(self.config.CHUNKS_OUTPUT, 'w') as f:
            json.dump(chunk_dicts, f, indent=2)
        
        # Print statistics
        by_type = {}
        for chunk in chunk_dicts:
            chunk_type = chunk['chunk_type']
            by_type[chunk_type] = by_type.get(chunk_type, 0) + 1
        
        logger.info(f"Chunking complete:")
        logger.info(f"  - Total chunks: {len(chunk_dicts)}")
        for chunk_type, count in sorted(by_type.items()):
            logger.info(f"  - {chunk_type.capitalize()} chunks: {count}")
        
        return chunk_dicts
    
    def step_c_embed_and_index(self, chunks: List[Dict[str, Any]]) -> VectorStore:
        """
        Step C: Generate embeddings and build vector index.
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            Populated VectorStore
        """
        logger.info("=" * 80)
        logger.info("STEP C: Embedding Generation & Vector Indexing")
        logger.info("=" * 80)
        logger.info(f"Configuration:")
        logger.info(f"  - Embedding model: {self.config.EMBEDDING_MODEL}")
        logger.info(f"  - Index type: {self.config.INDEX_TYPE}")
        logger.info(f"  - Chunk types to index: {self.config.CHUNK_TYPES_TO_INDEX}")
        logger.info(f"  - Use reranking: {self.config.USE_RERANKING}")
        if self.config.USE_RERANKING:
            logger.info(f"  - Reranker model: {self.config.RERANKER_MODEL}")
        
        # Filter chunks to index
        chunks_to_index = [
            c for c in chunks
            if c['chunk_type'] in self.config.CHUNK_TYPES_TO_INDEX
        ]
        
        logger.info(f"Indexing {len(chunks_to_index)}/{len(chunks)} chunks")
        
        # Initialize embedding model
        logger.info("Initializing embedding model...")
        self.embedding_model = EmbeddingModel(self.config.EMBEDDING_MODEL)
        
        # Generate embeddings
        texts = [c['text'] for c in chunks_to_index]
        embeddings = self.embedding_model.embed_texts(
            texts,
            batch_size=self.config.EMBEDDING_BATCH_SIZE,
            show_progress=True
        )
        
        # Initialize vector store
        self.vector_store = VectorStore(
            embedding_dimension=self.embedding_model.embedding_dimension,
            index_type=self.config.INDEX_TYPE
        )
        
        # Add chunks to store
        self.vector_store.add_chunks(embeddings, chunks_to_index)
        
        # Initialize reranker if enabled (Bonus feature)
        if self.config.USE_RERANKING:
            logger.info("Initializing reranker model (Bonus feature)...")
            try:
                self.reranker = RerankerModel(self.config.RERANKER_MODEL)
                logger.info("Reranker initialized successfully")
            except Exception as e:
                logger.warning(f"Failed to initialize reranker: {e}")
                self.reranker = None
        
        # Save vector store
        logger.info(f"Saving vector store to {self.config.OUTPUT_DIR}")
        self.vector_store.save(str(self.config.OUTPUT_DIR))
        
        logger.info("Vector store created and saved successfully!")
        return self.vector_store
    
    def run_full_pipeline(self):
        """Run the complete pipeline from documents to indexed vectors."""
        try:
            logger.info("Starting full RAG pipeline...")
            logger.info("=" * 80)
            
            # Load metadata
            metadata = self.load_metadata()
            
            # Step A: Load documents
            documents = self.step_a_load_documents(metadata)
            if not documents:
                logger.error("No documents loaded. Exiting.")
                return False
            
            # Step B: Chunk documents
            chunks = self.step_b_chunk_documents(documents)
            if not chunks:
                logger.error("No chunks created. Exiting.")
                return False
            
            # Step C: Embed and index
            vector_store = self.step_c_embed_and_index(chunks)
            
            logger.info("=" * 80)
            logger.info("Pipeline completed successfully!")
            logger.info("=" * 80)
            logger.info(f"Vector store saved to: {self.config.OUTPUT_DIR}")
            logger.info(f"Chunks saved to: {self.config.CHUNKS_OUTPUT}")
            logger.info(f"Total vectors indexed: {vector_store.index.ntotal}")
            
            return True
            
        except Exception as e:
            logger.error(f"Pipeline failed with error: {e}", exc_info=True)
            return False


def main():
    """Main entry point for the pipeline."""
    parser = argparse.ArgumentParser(
        description="RAG Pipeline for Climate & Weather SME Agent"
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        help='Path to data directory (default: ./data)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Path to output directory for vector store (default: ./vector_store)'
    )
    parser.add_argument(
        '--embedding-model',
        type=str,
        default="BAAI/bge-large-en-v1.5",
        help='Embedding model name (default: BAAI/bge-large-en-v1.5)'
    )
    parser.add_argument(
        '--no-reranking',
        action='store_true',
        help='Disable reranking (bonus feature)'
    )
    parser.add_argument(
        '--semantic-chunking',
        action='store_true',
        help='Enable semantic chunking (requires model download)'
    )
    
    args = parser.parse_args()
    
    # Configure
    config = Config()
    
    if args.data_dir:
        config.DATA_DIR = Path(args.data_dir)
    
    if args.output_dir:
        config.OUTPUT_DIR = Path(args.output_dir)
    
    if args.embedding_model:
        config.EMBEDDING_MODEL = args.embedding_model
    
    if args.no_reranking:
        config.USE_RERANKING = False
    
    if args.semantic_chunking:
        config.USE_SEMANTIC_CHUNKING = True
    
    # Run pipeline
    pipeline = Pipeline(config)
    success = pipeline.run_full_pipeline()
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
