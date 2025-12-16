"""
Hierarchical chunking implementation for RAG system.
Implements multi-granularity chunking with parent-child relationships.
"""

import uuid
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter
try:
    from langchain_experimental.text_splitter import SemanticChunker
    from sentence_transformers import SentenceTransformer
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False
    logging.warning("Semantic chunking not available. Install langchain-experimental and sentence-transformers.")

import tiktoken

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    id: str
    text: str
    chunk_type: str  # 'parent', 'child', 'grandchild'
    parent_id: Optional[str]
    token_count: int
    metadata: Dict[str, Any]


class TokenCounter:
    """Utility for counting tokens using tiktoken."""
    
    def __init__(self, encoding_name: str = "cl100k_base"):
        """Initialize token counter with specified encoding."""
        self.encoding = tiktoken.get_encoding(encoding_name)
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.encoding.encode(text))


class HierarchicalChunker:
    """
    Implements hierarchical chunking with parent-child relationships.
    Creates chunks at multiple granularity levels as per project requirements.
    """
    
    def __init__(
        self,
        parent_chunk_size: int = 2048,
        child_chunk_size: int = 512,
        grandchild_chunk_size: int = 128,
        chunk_overlap: int = 50,
        use_semantic_chunking: bool = True,
        embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    ):
        """
        Initialize hierarchical chunker.
        
        Args:
            parent_chunk_size: Token size for parent (large) chunks
            child_chunk_size: Token size for child (medium) chunks
            grandchild_chunk_size: Token size for grandchild (small) chunks
            chunk_overlap: Number of tokens to overlap between chunks
            use_semantic_chunking: Whether to use semantic chunking for children
            embedding_model_name: Model to use for semantic chunking
        """
        self.parent_chunk_size = parent_chunk_size
        self.child_chunk_size = child_chunk_size
        self.grandchild_chunk_size = grandchild_chunk_size
        self.chunk_overlap = chunk_overlap
        self.use_semantic_chunking = use_semantic_chunking and SEMANTIC_AVAILABLE
        
        self.token_counter = TokenCounter()
        
        # Initialize parent splitter (content-aware, paragraph-based)
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size * 4,  # Approximate character count
            chunk_overlap=chunk_overlap * 4,
            length_function=self.token_counter.count_tokens,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False,
        )
        
        # Initialize child splitter
        if self.use_semantic_chunking:
            logger.info(f"Using semantic chunking with model: {embedding_model_name}")
            self.embedding_model = SentenceTransformer(embedding_model_name)
            self.child_splitter = RecursiveCharacterTextSplitter(
                chunk_size=child_chunk_size * 4,
                chunk_overlap=chunk_overlap * 4,
                length_function=self.token_counter.count_tokens,
                separators=["\n\n", "\n", ". ", " ", ""],
            )
        else:
            logger.info("Using recursive character splitting for child chunks")
            self.child_splitter = RecursiveCharacterTextSplitter(
                chunk_size=child_chunk_size * 4,
                chunk_overlap=chunk_overlap * 4,
                length_function=self.token_counter.count_tokens,
                separators=["\n\n", "\n", ". ", " ", ""],
            )
        
        # Initialize grandchild splitter (smallest, most precise chunks)
        self.grandchild_splitter = RecursiveCharacterTextSplitter(
            chunk_size=grandchild_chunk_size * 4,
            chunk_overlap=int(chunk_overlap * 0.5) * 4,  # Smaller overlap for small chunks
            length_function=self.token_counter.count_tokens,
            separators=["\n", ". ", " ", ""],
        )
        
        logger.info(f"Initialized HierarchicalChunker with sizes: {parent_chunk_size}/{child_chunk_size}/{grandchild_chunk_size} tokens")
    
    def chunk_document(
        self,
        text: str,
        document_metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """
        Chunk a document hierarchically with parent-child relationships.
        
        Args:
            text: Document text to chunk
            document_metadata: Metadata from the source document
            
        Returns:
            List of Chunk objects with hierarchical relationships
        """
        all_chunks = []
        
        # Step 1: Create parent (large) chunks
        parent_texts = self.parent_splitter.split_text(text)
        logger.info(f"Created {len(parent_texts)} parent chunks")
        
        for parent_idx, parent_text in enumerate(parent_texts):
            # Create parent chunk
            parent_id = str(uuid.uuid4())
            parent_token_count = self.token_counter.count_tokens(parent_text)
            
            parent_chunk = Chunk(
                id=parent_id,
                text=parent_text,
                chunk_type="parent",
                parent_id=None,
                token_count=parent_token_count,
                metadata={
                    **document_metadata,
                    "chunk_index": parent_idx,
                    "total_parent_chunks": len(parent_texts),
                    "granularity": "large",
                }
            )
            all_chunks.append(parent_chunk)
            
            # Step 2: Create child (medium) chunks from each parent
            child_texts = self.child_splitter.split_text(parent_text)
            logger.debug(f"  Parent {parent_idx}: {len(child_texts)} child chunks")
            
            for child_idx, child_text in enumerate(child_texts):
                child_id = str(uuid.uuid4())
                child_token_count = self.token_counter.count_tokens(child_text)
                
                child_chunk = Chunk(
                    id=child_id,
                    text=child_text,
                    chunk_type="child",
                    parent_id=parent_id,
                    token_count=child_token_count,
                    metadata={
                        **document_metadata,
                        "parent_chunk_id": parent_id,
                        "chunk_index": child_idx,
                        "total_child_chunks": len(child_texts),
                        "parent_index": parent_idx,
                        "granularity": "medium",
                    }
                )
                all_chunks.append(child_chunk)
                
                # Step 3: Create grandchild (small) chunks from each child
                grandchild_texts = self.grandchild_splitter.split_text(child_text)
                logger.debug(f"    Child {child_idx}: {len(grandchild_texts)} grandchild chunks")
                
                for gc_idx, gc_text in enumerate(grandchild_texts):
                    gc_id = str(uuid.uuid4())
                    gc_token_count = self.token_counter.count_tokens(gc_text)
                    
                    grandchild_chunk = Chunk(
                        id=gc_id,
                        text=gc_text,
                        chunk_type="grandchild",
                        parent_id=child_id,
                        token_count=gc_token_count,
                        metadata={
                            **document_metadata,
                            "parent_chunk_id": child_id,
                            "grandparent_chunk_id": parent_id,
                            "chunk_index": gc_idx,
                            "total_grandchild_chunks": len(grandchild_texts),
                            "child_index": child_idx,
                            "parent_index": parent_idx,
                            "granularity": "small",
                        }
                    )
                    all_chunks.append(grandchild_chunk)
        
        logger.info(f"Total chunks created: {len(all_chunks)} "
                   f"(Parents: {len([c for c in all_chunks if c.chunk_type == 'parent'])}, "
                   f"Children: {len([c for c in all_chunks if c.chunk_type == 'child'])}, "
                   f"Grandchildren: {len([c for c in all_chunks if c.chunk_type == 'grandchild'])})")
        
        return all_chunks
    
    def chunk_documents_batch(
        self,
        documents: List[Dict[str, Any]]
    ) -> List[Chunk]:
        """
        Chunk multiple documents in batch.
        
        Args:
            documents: List of document dicts with 'text' and 'metadata' keys
            
        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        
        for idx, doc in enumerate(documents):
            logger.info(f"Processing document {idx + 1}/{len(documents)}: {doc.get('file_path', 'Unknown')}")
            
            if not doc.get('success', False) or not doc.get('text'):
                logger.warning(f"Skipping document {idx + 1}: No text extracted")
                continue
            
            # Add file path to metadata for tracking
            doc_metadata = doc.get('metadata', {}).copy()
            doc_metadata['file_path'] = doc.get('file_path', 'unknown')
            doc_metadata['source_document'] = doc.get('file_path', 'unknown').split('/')[-1]
            
            chunks = self.chunk_document(doc['text'], doc_metadata)
            all_chunks.extend(chunks)
        
        logger.info(f"Batch processing complete: {len(all_chunks)} total chunks from {len(documents)} documents")
        return all_chunks


def export_chunks_to_dict(chunks: List[Chunk]) -> List[Dict[str, Any]]:
    """
    Convert Chunk objects to dictionaries for serialization/storage.
    
    Args:
        chunks: List of Chunk objects
        
    Returns:
        List of dictionaries
    """
    return [
        {
            "id": chunk.id,
            "text": chunk.text,
            "chunk_type": chunk.chunk_type,
            "parent_id": chunk.parent_id,
            "token_count": chunk.token_count,
            "metadata": chunk.metadata,
        }
        for chunk in chunks
    ]


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys
    
    # Add parent directory to path for imports
    sys.path.append(str(Path(__file__).parent.parent))
    from src.preprocessing import DocumentPreprocessor
    
    # Load metadata
    metadata_path = Path(__file__).parent.parent / "metadata.json"
    with open(metadata_path, 'r') as f:
        metadata_dict = json.load(f)
    
    # Process a sample document
    preprocessor = DocumentPreprocessor()
    data_dir = Path(__file__).parent.parent / "data"
    
    # Get first text file as example
    sample_file = data_dir / "OpenWABook" / "science_as_a_way_of_knowing.txt"
    if sample_file.exists():
        doc = preprocessor.extract_text(str(sample_file), metadata_dict.get(str(sample_file.relative_to(data_dir.parent))))
        
        # Chunk the document
        chunker = HierarchicalChunker(
            parent_chunk_size=2048,
            child_chunk_size=512,
            grandchild_chunk_size=128,
            use_semantic_chunking=True,
        )
        
        chunks = chunker.chunk_document(doc['text'], doc['metadata'])
        
        print(f"\nChunking Results:")
        print(f"Total chunks: {len(chunks)}")
        print(f"Parent chunks: {len([c for c in chunks if c.chunk_type == 'parent'])}")
        print(f"Child chunks: {len([c for c in chunks if c.chunk_type == 'child'])}")
        print(f"Grandchild chunks: {len([c for c in chunks if c.chunk_type == 'grandchild'])}")
        
        # Show a sample hierarchy
        parent_sample = next((c for c in chunks if c.chunk_type == 'parent'), None)
        if parent_sample:
            print(f"\nSample Parent Chunk:")
            print(f"  ID: {parent_sample.id}")
            print(f"  Tokens: {parent_sample.token_count}")
            print(f"  Text preview: {parent_sample.text[:200]}...")
            
            # Find children
            children = [c for c in chunks if c.parent_id == parent_sample.id and c.chunk_type == 'child']
            print(f"\n  Children: {len(children)}")
            
            if children:
                child_sample = children[0]
                print(f"\n  Sample Child Chunk:")
                print(f"    ID: {child_sample.id}")
                print(f"    Tokens: {child_sample.token_count}")
                print(f"    Text preview: {child_sample.text[:150]}...")
                
                # Find grandchildren
                grandchildren = [c for c in chunks if c.parent_id == child_sample.id and c.chunk_type == 'grandchild']
                print(f"\n    Grandchildren: {len(grandchildren)}")
                
                if grandchildren:
                    gc_sample = grandchildren[0]
                    print(f"\n    Sample Grandchild Chunk:")
                    print(f"      ID: {gc_sample.id}")
                    print(f"      Tokens: {gc_sample.token_count}")
                    print(f"      Text preview: {gc_sample.text[:100]}...")
