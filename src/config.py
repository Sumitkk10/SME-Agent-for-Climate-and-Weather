"""
Configuration settings for the RAG pipeline.
Modify these settings to customize the behavior of Steps B and C.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ChunkingConfig:
    """Configuration for Step B: Document Chunking."""
    
    # Hierarchical chunk sizes (in tokens)
    # Following project requirements for multi-granularity
    parent_chunk_size: int = 2048      # Large chunks for broad context
    child_chunk_size: int = 512        # Medium chunks for balanced retrieval
    grandchild_chunk_size: int = 128   # Small chunks for precise retrieval
    
    # Overlap between chunks (in tokens)
    chunk_overlap: int = 50
    
    # Chunking strategy
    use_semantic_chunking: bool = False  # True = semantic, False = recursive character
    
    # Separators for recursive character splitting
    # Prioritized list - will split at higher priority first
    separators: list = None
    
    def __post_init__(self):
        if self.separators is None:
            # Default separators for scientific documents
            self.separators = [
                "\n\n",    # Paragraph breaks
                "\n",      # Line breaks
                ". ",      # Sentence breaks
                " ",       # Word breaks
                ""         # Character breaks (last resort)
            ]


@dataclass
class EmbeddingConfig:
    """Configuration for Step C: Embedding Generation."""
    
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    
    # Batch size for embedding generation
    batch_size: int = 32
    
    # Normalize embeddings for cosine similarity
    normalize_embeddings: bool = True


@dataclass
class IndexingConfig:
    """Configuration for Step C: Vector Indexing."""
    
    # FAISS index type
    # Options:
    #   - "IndexFlatIP" - Inner product (cosine similarity with normalized vectors)
    #   - "IndexFlatL2" - L2 distance
    index_type: str = "IndexFlatIP"
    
    # Options: ["parent"], ["child"], ["grandchild"], or any combination
    # Recommended: ["grandchild"] for precise retrieval with parent context retrieval
    chunk_types_to_index: list = None
    
    def __post_init__(self):
        if self.chunk_types_to_index is None:
            self.chunk_types_to_index = ["grandchild"]


@dataclass
class RerankingConfig:
    """Configuration for reranking (Bonus feature)."""
    
    # Enable reranking
    use_reranking: bool = True
    
    # Reranker model
    # Options:
    #   - "BAAI/bge-reranker-large" (recommended, highest quality)
    #   - "BAAI/bge-reranker-base" (faster alternative)
    reranker_model: str = "BAAI/bge-reranker-large"
    
    # Number of candidates to retrieve before reranking
    rerank_candidates: int = 20


@dataclass
class PathConfig:
    """Configuration for file paths."""
    
    # Data directory containing documents
    data_dir: Path = Path("data")
    
    # Metadata file
    metadata_file: Path = Path("metadata.json")
    
    # Output directory for vector store
    vector_store_dir: Path = Path("vector_store")
    
    # Output file for chunks (JSON format for inspection)
    chunks_output_file: Path = Path("chunks_output.json")
    
    # Logs directory
    logs_dir: Path = Path("logs")


@dataclass
class RAGConfig:
    """Complete configuration for the RAG pipeline."""
    
    # Sub-configurations
    chunking: ChunkingConfig = None
    embedding: EmbeddingConfig = None
    indexing: IndexingConfig = None
    reranking: RerankingConfig = None
    paths: PathConfig = None
    
    def __post_init__(self):
        if self.chunking is None:
            self.chunking = ChunkingConfig()
        if self.embedding is None:
            self.embedding = EmbeddingConfig()
        if self.indexing is None:
            self.indexing = IndexingConfig()
        if self.reranking is None:
            self.reranking = RerankingConfig()
        if self.paths is None:
            self.paths = PathConfig()
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            "chunking": {
                "parent_chunk_size": self.chunking.parent_chunk_size,
                "child_chunk_size": self.chunking.child_chunk_size,
                "grandchild_chunk_size": self.chunking.grandchild_chunk_size,
                "chunk_overlap": self.chunking.chunk_overlap,
                "use_semantic_chunking": self.chunking.use_semantic_chunking,
            },
            "embedding": {
                "embedding_model": self.embedding.embedding_model,
                "batch_size": self.embedding.batch_size,
                "normalize_embeddings": self.embedding.normalize_embeddings,
            },
            "indexing": {
                "index_type": self.indexing.index_type,
                "chunk_types_to_index": self.indexing.chunk_types_to_index,
            },
            "reranking": {
                "use_reranking": self.reranking.use_reranking,
                "reranker_model": self.reranking.reranker_model,
                "rerank_candidates": self.reranking.rerank_candidates,
            },
            "paths": {
                "data_dir": str(self.paths.data_dir),
                "metadata_file": str(self.paths.metadata_file),
                "vector_store_dir": str(self.paths.vector_store_dir),
                "chunks_output_file": str(self.paths.chunks_output_file),
            }
        }


default_config = RAGConfig()


if __name__ == "__main__":
    import json
    
    config = RAGConfig()
    print("Default RAG Configuration:")
    print(json.dumps(config.to_dict(), indent=2))
