"""
Source package for RAG pipeline components.

Modules:
- preprocessing: Document loading and text extraction (Step A)
- chunking: Hierarchical document chunking (Step B)
- indexing: Embedding and vector storage (Step C)
- config: Configuration management
- sme: SME capabilities (Step D)
- curriculum: Curriculum planning/export helpers (Step D)
- agent: Conversational agent with planning (Step E)
- llm: LLM integration (Step F)
- rag: RAG pipeline (Step G)
- tools: Tool-using capabilities (Step H)
"""

# Steps A-C: Core RAG components
from src.preprocessing import DocumentPreprocessor
from src.chunking import HierarchicalChunker, Chunk, export_chunks_to_dict
from src.indexing import (
    EmbeddingModel,
    RerankerModel,
    VectorStore,
    HierarchicalRetriever
)
from src.config import RAGConfig, ChunkingConfig, EmbeddingConfig, IndexingConfig

# Step D: SME Capabilities
from src.sme import SMEAgent, QueryAnalyzer, ResponseFormatter, SMEResponse
from src.curriculum import (
    CurriculumPlanner,
    CurriculumExporter,
    CurriculumPlan,
    LessonPlan,
    LLMCurriculumGenerator,
)
from src.query_classifier import LLMQueryClassifier, ClassificationResult

# Step E: Agent System
from src.agent import ConversationalAgent, QueryIntent, ConversationState

# Step F: LLM Integration
from src.llm import LLMFactory, LLMConfig, PromptTemplate, BaseLLM

# Step G: RAG Integration
from src.rag import RAGPipeline, ContextFormatter, RelevanceFilter, RAGOutput

# Step H: Tools
from src.tools import (
    ToolRegistry,
    RetrievalTool,
    CalculatorTool,
    SourceLookupTool,
    DefinitionTool,
    EmailTool,
    ToolResult
)

__all__ = [
    # Steps A-C
    'DocumentPreprocessor',
    'HierarchicalChunker',
    'Chunk',
    'export_chunks_to_dict',
    'EmbeddingModel',
    'RerankerModel',
    'VectorStore',
    'HierarchicalRetriever',
    'RAGConfig',
    'ChunkingConfig',
    'EmbeddingConfig',
    'IndexingConfig',
    # Step D
    'SMEAgent',
    'QueryAnalyzer',
    'ResponseFormatter',
    'SMEResponse',
    'CurriculumPlanner',
    'CurriculumExporter',
    'CurriculumPlan',
    'LessonPlan',
    'LLMCurriculumGenerator',
    'LLMQueryClassifier',
    'ClassificationResult',
    # Step E
    'ConversationalAgent',
    'QueryIntent',
    'ConversationState',
    # Step F
    'LLMFactory',
    'LLMConfig',
    'PromptTemplate',
    'BaseLLM',
    # Step G
    'RAGPipeline',
    'ContextFormatter',
    'RelevanceFilter',
    'RAGOutput',
    # Step H
    'ToolRegistry',
    'RetrievalTool',
    'CalculatorTool',
    'SourceLookupTool',
    'DefinitionTool',
    'ToolResult',
]
