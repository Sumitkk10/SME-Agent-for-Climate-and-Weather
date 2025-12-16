"""
Embedding and indexing pipeline for RAG system.
Implements vector storage with FAISS and supports hierarchical retrieval.
"""

import os
import pickle
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import logging
import json
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingModel:
    """
    Wrapper for sentence-transformers embedding model.
    Uses BAAI/bge-large-en-v1.5 as recommended in the implementation strategy.
    """
    
    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5"):
        """
        Initialize embedding model.
        
        Args:
            model_name: Name of the sentence-transformers model
        """
        self.model_name = model_name
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Model loaded. Embedding dimension: {self.embedding_dimension}")
    
    def embed_texts(self, texts: List[str], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            batch_size: Batch size for embedding
            show_progress: Whether to show progress bar
            
        Returns:
            Numpy array of embeddings with shape (len(texts), embedding_dimension)
        """
        logger.info(f"Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True  # Normalize for cosine similarity
        )
        logger.info(f"Embeddings generated: shape {embeddings.shape}")
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query.
        
        Args:
            query: Query text
            
        Returns:
            Numpy array embedding
        """
        # Add instruction prefix for BGE models to improve retrieval
        query_with_instruction = f"Represent this sentence for searching relevant passages: {query}"
        embedding = self.model.encode(
            [query_with_instruction],
            normalize_embeddings=True
        )
        return embedding[0]


class RerankerModel:
    """
    Cross-encoder reranker for improving retrieval precision.
    Uses BGE reranker as specified in the project requirements.
    """
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-large"):
        """
        Initialize reranker model.
        
        Args:
            model_name: Name of the cross-encoder reranker model
        """
        self.model_name = model_name
        logger.info(f"Loading reranker model: {model_name}")
        self.model = CrossEncoder(model_name)
        logger.info("Reranker model loaded")
    
    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        """
        Rerank documents based on relevance to query.
        
        Args:
            query: Query text
            documents: List of document texts
            top_k: Number of top results to return (None = all)
            
        Returns:
            List of tuples (document_index, relevance_score) sorted by score
        """
        if not documents:
            return []
        
        # Create query-document pairs
        pairs = [[query, doc] for doc in documents]
        
        # Get relevance scores
        scores = self.model.predict(pairs)
        
        # Create list of (index, score) tuples and sort
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        
        if top_k:
            ranked = ranked[:top_k]
        
        logger.info(f"Reranked {len(documents)} documents, returning top {len(ranked)}")
        return ranked


class VectorStore:
    """
    FAISS-based vector store for hierarchical chunk retrieval.
    Supports parent-child relationships and hybrid search.
    """
    
    def __init__(self, embedding_dimension: int, index_type: str = "IndexFlatIP"):
        """
        Initialize vector store.
        
        Args:
            embedding_dimension: Dimension of embeddings
            index_type: Type of FAISS index ('IndexFlatIP' for inner product/cosine)
        """
        self.embedding_dimension = embedding_dimension
        self.index_type = index_type
        
        # Create FAISS index
        if index_type == "IndexFlatIP":
            # Inner product index (good for normalized embeddings/cosine similarity)
            self.index = faiss.IndexFlatIP(embedding_dimension)
        elif index_type == "IndexFlatL2":
            # L2 distance index
            self.index = faiss.IndexFlatL2(embedding_dimension)
        else:
            raise ValueError(f"Unsupported index type: {index_type}")
        
        # Store metadata for each vector
        self.metadata_store: List[Dict[str, Any]] = []
        self.id_to_index: Dict[str, int] = {}
        
        logger.info(f"Initialized FAISS {index_type} with dimension {embedding_dimension}")
    
    def add_chunks(
        self,
        embeddings: np.ndarray,
        chunk_data: List[Dict[str, Any]]
    ):
        """
        Add chunks to the vector store.
        
        Args:
            embeddings: Numpy array of embeddings
            chunk_data: List of chunk metadata dictionaries
        """
        if len(embeddings) != len(chunk_data):
            raise ValueError("Number of embeddings must match number of chunks")
        
        # Ensure embeddings are normalized for cosine similarity
        if self.index_type == "IndexFlatIP":
            faiss.normalize_L2(embeddings)
        
        # Add to FAISS index
        start_idx = self.index.ntotal
        self.index.add(embeddings)
        
        # Store metadata
        for i, chunk in enumerate(chunk_data):
            idx = start_idx + i
            self.metadata_store.append(chunk)
            self.id_to_index[chunk['id']] = idx
        
        logger.info(f"Added {len(chunk_data)} chunks to vector store. Total: {self.index.ntotal}")
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        chunk_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            chunk_type: Filter by chunk type (e.g., 'child', 'grandchild')
            
        Returns:
            List of chunk metadata with similarity scores
        """
        if self.index.ntotal == 0:
            logger.warning("Vector store is empty")
            return []
        
        # Ensure query is normalized
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        if self.index_type == "IndexFlatIP":
            faiss.normalize_L2(query_embedding)
        
        # Search with oversampling if filtering is needed
        search_k = top_k * 5 if chunk_type else top_k
        search_k = min(search_k, self.index.ntotal)
        
        distances, indices = self.index.search(query_embedding, search_k)
        
        # Prepare results
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty slots
                continue
            
            chunk = self.metadata_store[idx].copy()
            chunk['similarity_score'] = float(dist)
            
            # Filter by chunk type if specified
            if chunk_type and chunk.get('chunk_type') != chunk_type:
                continue
            
            results.append(chunk)
            
            if len(results) >= top_k:
                break
        
        logger.info(f"Search returned {len(results)} results")
        return results
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a chunk by its ID.
        
        Args:
            chunk_id: Chunk ID
            
        Returns:
            Chunk metadata or None if not found
        """
        idx = self.id_to_index.get(chunk_id)
        if idx is not None:
            return self.metadata_store[idx]
        return None
    
    def get_parent_context(self, chunk: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Get the parent chunk for a given chunk.
        
        Args:
            chunk: Child chunk metadata
            
        Returns:
            Parent chunk metadata or None
        """
        parent_id = chunk.get('parent_id')
        if parent_id:
            return self.get_chunk_by_id(parent_id)
        return None
    
    def save(self, directory: str):
        """
        Save the vector store to disk.
        
        Args:
            directory: Directory to save to
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        index_path = directory / "faiss_index.bin"
        faiss.write_index(self.index, str(index_path))
        logger.info(f"Saved FAISS index to {index_path}")
        
        # Save metadata
        metadata_path = directory / "metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'metadata_store': self.metadata_store,
                'id_to_index': self.id_to_index,
                'embedding_dimension': self.embedding_dimension,
                'index_type': self.index_type
            }, f)
        logger.info(f"Saved metadata to {metadata_path}")
        
        # Save configuration
        config_path = directory / "config.json"
        with open(config_path, 'w') as f:
            json.dump({
                'embedding_dimension': self.embedding_dimension,
                'index_type': self.index_type,
                'num_vectors': self.index.ntotal
            }, f, indent=2)
        logger.info(f"Saved configuration to {config_path}")
    
    @classmethod
    def load(cls, directory: str) -> 'VectorStore':
        """
        Load a vector store from disk.
        
        Args:
            directory: Directory to load from
            
        Returns:
            Loaded VectorStore instance
        """
        directory = Path(directory)
        
        # Load metadata
        metadata_path = directory / "metadata.pkl"
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
        
        # Create instance
        store = cls(
            embedding_dimension=data['embedding_dimension'],
            index_type=data['index_type']
        )
        
        # Load FAISS index
        index_path = directory / "faiss_index.bin"
        store.index = faiss.read_index(str(index_path))
        
        # Restore metadata
        store.metadata_store = data['metadata_store']
        store.id_to_index = data['id_to_index']
        
        logger.info(f"Loaded vector store from {directory} with {store.index.ntotal} vectors")
        return store


def _simple_tokenize(text: str) -> List[str]:
    """Simple tokenizer for keyword search."""
    if not text:
        return []
    return re.findall(r"[a-z0-9]+", text.lower())


class KeywordSearchIndex:
    """
    Lightweight keyword index using BM25 for lexical matching.
    """

    def __init__(self, chunks: List[Dict[str, Any]]):
        self.chunks: List[Dict[str, Any]] = []
        self.tokenized_docs: List[List[str]] = []

        for chunk in chunks:
            text = chunk.get('text', '')
            if not text:
                continue
            tokens = _simple_tokenize(text)
            if not tokens:
                continue
            # Store a shallow copy to avoid mutating the original metadata store
            self.chunks.append(chunk)
            self.tokenized_docs.append(tokens)

        if self.tokenized_docs:
            self.bm25 = BM25Okapi(self.tokenized_docs)
            logger.info(f"Keyword index initialized with {len(self.tokenized_docs)} documents")
        else:
            self.bm25 = None
            logger.warning("Keyword index initialized with 0 documents (no text available)")

    def search(
        self,
        query: str,
        top_k: int = 20,
        chunk_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Search keyword index using BM25."""
        if not self.bm25:
            return []

        query_tokens = _simple_tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        if not np.any(scores):
            return []

        # Get indices of top scores
        candidates = np.argsort(scores)[::-1]
        results = []
        for idx in candidates:
            score = float(scores[idx])
            if score <= 0:
                break

            chunk = self.chunks[idx]
            if chunk_type and chunk.get('chunk_type') != chunk_type:
                continue

            chunk_copy = chunk.copy()
            chunk_copy['bm25_score'] = score
            results.append(chunk_copy)

            if len(results) >= top_k:
                break

        return results


class HierarchicalRetriever:
    """
    Implements hierarchical retrieval with optional reranking.
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        embedding_model: EmbeddingModel,
        reranker: Optional[RerankerModel] = None
    ):
        """
        Initialize hierarchical retriever.
        
        Args:
            vector_store: Vector store instance
            embedding_model: Embedding model for queries
            reranker: Optional reranker model
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.keyword_index = KeywordSearchIndex(self.vector_store.metadata_store)
        self.score_weights = {
            'dense': 0.5,
            'keyword': 0.3,
            'rerank': 0.2
        }
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        retrieval_level: str = "grandchild",
        include_parent_context: bool = True,
        use_reranking: bool = True,
        rerank_top_k: int = 20,
        metadata_filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks for a query.
        
        Args:
            query: Query text
            top_k: Number of final results to return
            retrieval_level: Level to retrieve at ('parent', 'child', 'grandchild')
            include_parent_context: Whether to include parent chunks in results
            use_reranking: Whether to use reranking
            rerank_top_k: Number of candidates to retrieve before reranking
            
        Returns:
            List of retrieved chunks with metadata
        """
        # Generate query embedding
        query_embedding = self.embedding_model.embed_query(query)
        
        # Initial dense retrieval
        initial_k = max(top_k, rerank_top_k)
        dense_results = self.vector_store.search(
            query_embedding,
            top_k=initial_k,
            chunk_type=retrieval_level
        )
        dense_results = dense_results[:initial_k]

        # Keyword retrieval
        keyword_results = self.keyword_index.search(
            query,
            top_k=initial_k,
            chunk_type=retrieval_level
        )

        combined_candidates: Dict[str, Dict[str, Any]] = {}

        def _add_candidate(chunk: Dict[str, Any]):
            chunk_id = chunk.get('id')
            if not chunk_id:
                return
            existing = combined_candidates.get(chunk_id, {})
            merged = existing or chunk
            # Preserve text/metadata from existing if already present
            if existing:
                merged = existing
                merged.update({k: v for k, v in chunk.items() if k not in merged})
            combined_candidates[chunk_id] = merged

        for result in dense_results:
            result.setdefault('similarity_score', result.get('similarity_score', 0.0))
            _add_candidate(result)

        for result in keyword_results:
            _add_candidate(result)

        candidates = list(combined_candidates.values())
        if not candidates:
            return []

        # Apply metadata filters
        if metadata_filters:
            candidates = [
                c for c in candidates
                if self._passes_metadata_filters(c, metadata_filters)
            ]
            if not candidates:
                return []

        dense_scores = {
            c['id']: c.get('similarity_score', 0.0)
            for c in candidates if 'similarity_score' in c
        }
        keyword_scores = {
            c['id']: c.get('bm25_score', 0.0)
            for c in candidates if 'bm25_score' in c
        }

        rerank_scores: Dict[str, float] = {}
        if use_reranking and self.reranker:
            texts = [c['text'] for c in candidates]
            reranked = self.reranker.rerank(query, texts, top_k=len(candidates))
            # rerank returns indices relative to provided list
            for idx, score in reranked:
                chunk_id = candidates[idx]['id']
                rerank_scores[chunk_id] = float(score)

        dense_norm = self._normalize_scores(dense_scores)
        keyword_norm = self._normalize_scores(keyword_scores)
        rerank_norm = self._normalize_scores(rerank_scores)

        for candidate in candidates:
            cid = candidate['id']
            hybrid_score = (
                self.score_weights['dense'] * dense_norm.get(cid, 0.0) +
                self.score_weights['keyword'] * keyword_norm.get(cid, 0.0) +
                self.score_weights['rerank'] * rerank_norm.get(cid, 0.0)
            )
            candidate['hybrid_score'] = hybrid_score
            candidate['score'] = hybrid_score
            if cid in dense_norm:
                candidate['normalized_dense_score'] = dense_norm[cid]
            if cid in keyword_norm:
                candidate['normalized_keyword_score'] = keyword_norm[cid]
            if cid in rerank_norm:
                candidate['normalized_rerank_score'] = rerank_norm[cid]

        # Sort by hybrid score
        candidates.sort(key=lambda c: c.get('hybrid_score', 0.0), reverse=True)
        results = candidates[:top_k]
        
        # Add parent context if requested
        if include_parent_context:
            for result in results:
                parent = self.vector_store.get_parent_context(result)
                if parent:
                    result['parent_context'] = parent.get('text', '')
                    result['parent_metadata'] = {
                        k: v for k, v in parent.items()
                        if k not in ['text', 'id']
                    }
        
        return results

    @staticmethod
    def _normalize_scores(score_map: Dict[str, float]) -> Dict[str, float]:
        if not score_map:
            return {}
        values = list(score_map.values())
        min_val = min(values)
        max_val = max(values)
        if max_val - min_val < 1e-6:
            return {k: 1.0 for k in score_map}
        return {k: (v - min_val) / (max_val - min_val) for k, v in score_map.items()}

    @staticmethod
    def _passes_metadata_filters(chunk: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        metadata = chunk.get('metadata', {})
        for key, expected in filters.items():
            value = metadata.get(key, chunk.get(key))
            if isinstance(expected, (list, tuple, set)):
                if value not in expected:
                    return False
            else:
                if value != expected:
                    return False
        return True


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).parent.parent))
    
    from src.chunking import Chunk
    
    # Create sample chunks for testing
    sample_chunks = [
        Chunk(
            id="test-1",
            text="Climate change refers to long-term shifts in global temperatures and weather patterns.",
            chunk_type="grandchild",
            parent_id="parent-1",
            token_count=15,
            metadata={"subject": "Climate Change", "granularity": "small"}
        ),
        Chunk(
            id="test-2",
            text="The greenhouse effect is the process by which radiation from the atmosphere warms Earth's surface.",
            chunk_type="grandchild",
            parent_id="parent-1",
            token_count=18,
            metadata={"subject": "Atmospheric Science", "granularity": "small"}
        )
    ]
    
    chunk_dicts = [
        {
            "id": c.id,
            "text": c.text,
            "chunk_type": c.chunk_type,
            "parent_id": c.parent_id,
            "token_count": c.token_count,
            "metadata": c.metadata
        }
        for c in sample_chunks
    ]
    
    print("Testing embedding pipeline...")
    print(f"Sample chunks: {len(chunk_dicts)}")
    
    embedding_model = EmbeddingModel("BAAI/bge-small-en-v1.5")
    embeddings = embedding_model.embed_texts([c['text'] for c in chunk_dicts])
    print(f"Generated embeddings with shape: {embeddings.shape}")
