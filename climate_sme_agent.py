"""
K-12 Climate & Weather SME Agent - Complete System

This is the main application that integrates all components:
- Document retrieval (Steps A-C)
- SME capabilities (Step D)
- Agent system (Step E)
- LLM integration (Step F)
- RAG pipeline (Step G)
- Tool usage (Step H)
- System orchestration (Step I)

Usage:
    python climate_sme_agent.py --interactive
    python climate_sme_agent.py --query "What causes hurricanes?"
    python climate_sme_agent.py --demo
"""

import os
import sys
import argparse
import logging
import json
from pathlib import Path
from typing import Optional

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.indexing import HierarchicalRetriever, VectorStore, EmbeddingModel
from src.llm import LLMFactory, LLMConfig, PromptTemplate
from src.rag import RAGPipeline
from src.agent import ConversationalAgent
from src.query_classifier import LLMQueryClassifier
from src.tools import (
    ToolRegistry,
    RetrievalTool,
    CalculatorTool,
    SourceLookupTool,
    DefinitionTool,
    EmailTool
)
from src.guardrails import GuardrailManager
from src.curriculum import CurriculumPlanner, CurriculumExporter, LLMCurriculumGenerator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ClimateSMEAgent:
    """
    Complete K-12 Climate & Weather SME Agent system.
    """
    
    def __init__(
        self,
        vector_store_path: str = "./vector_store",
        llm_provider: str = "ollama",
        llm_model: str = "llama3.2",
        enable_tools: bool = True,
        enable_memory: bool = True
    ):
        """
        Initialize the complete SME agent system.
        
        Args:
            vector_store_path: Path to vector store directory
            llm_provider: LLM provider (ollama, openai, anthropic)
            llm_model: Model name
            enable_tools: Enable tool usage
            enable_memory: Enable conversation memory
        """
        logger.info("=" * 80)
        logger.info("Initializing K-12 Climate & Weather SME Agent")
        logger.info("=" * 80)
        
        self.vector_store_path = vector_store_path
        self.enable_tools = enable_tools
        self.query_classifier = None
        
        # Load components
        self._load_vector_store()
        self._initialize_llm(llm_provider, llm_model)
        self._initialize_query_classifier()
        self._initialize_rag_pipeline()

        # Curriculum planning helpers (must exist before agent initialization)
        self.curriculum_planner = CurriculumPlanner()
        self.curriculum_generator = LLMCurriculumGenerator(
            self.llm,
            fallback_planner=self.curriculum_planner,
        )

        # Guardrails manager
        self.guardrails = GuardrailManager()

        # Initialize tools before agent (so agent can access them)
        if enable_tools:
            self._initialize_tools()
        else:
            self.tool_registry = None

        self._initialize_agent(enable_memory)
        
        logger.info("✓ System initialization complete")
        logger.info("=" * 80)
    
    def _load_vector_store(self):
        """Load vector store and retriever."""
        logger.info("Loading vector store...")
        
        try:
            # Load vector store
            vector_store = VectorStore.load(self.vector_store_path)
            self.vector_store = vector_store
            
            # Initialize embedding model for queries
            logger.info("Loading embedding model...")
            embedding_model = EmbeddingModel("BAAI/bge-large-en-v1.5")
            self.embedding_model = embedding_model
            
            # Create retriever with embedding model
            self.retriever = HierarchicalRetriever(
                vector_store=vector_store,
                embedding_model=embedding_model
            )
            
            logger.info(f"✓ Vector store loaded: {self.vector_store.index.ntotal} vectors")
        except Exception as e:
            logger.error(f"Failed to load vector store: {e}")
            logger.error("Please run 'python build_index.py' first to create the vector store")
            raise
    
    def _initialize_llm(self, provider: str, model: str):
        """Initialize LLM."""
        logger.info(f"Initializing LLM: {provider}/{model}...")
        
        try:
            config = LLMConfig(
                provider=provider,
                model_name=model,
                temperature=0.7,
                max_tokens=10000,
            )
            
            self.llm = LLMFactory.create_llm(config)
            
            logger.info("✓ LLM initialized")
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}")
            if provider == "ollama":
                logger.info("Tip: Make sure Ollama is running. Install from: https://ollama.ai")
                logger.info(f"Tip: Run 'ollama pull {model}' to download the model")
            raise

    def _initialize_query_classifier(self):
        """Initialize the LLM-backed query classifier."""
        if not self.llm:
            self.query_classifier = None
            return
        
        try:
            self.query_classifier = LLMQueryClassifier(self.llm)
            logger.info("✓ Query classifier initialized")
        except Exception as e:
            logger.warning(f"Query classifier unavailable: {e}")
            self.query_classifier = None
    
    def _initialize_rag_pipeline(self):
        """Initialize RAG pipeline."""
        logger.info("Initializing RAG pipeline...")
        
        from src.rag import ContextFormatter, RelevanceFilter
        
        self.rag_pipeline = RAGPipeline(
            retriever=self.retriever,
            llm=self.llm,
            context_formatter=ContextFormatter(max_context_length=20000),
            relevance_filter=RelevanceFilter(min_score=0.3)
        )
        
        logger.info("✓ RAG pipeline initialized")
    
    def _initialize_agent(self, enable_memory: bool):
        """Initialize conversational agent."""
        logger.info("Initializing conversational agent...")
        
        self.agent = ConversationalAgent(
            rag_pipeline=self.rag_pipeline,
            llm=self.llm,
            enable_memory=enable_memory,
            max_history=10,
            query_classifier=self.query_classifier,
            curriculum_generator=self.curriculum_generator,
            curriculum_exporter=CurriculumExporter,
            tool_registry=self.tool_registry if hasattr(self, 'tool_registry') else None,
            guardrails=self.guardrails,
        )
        
        logger.info("✓ Conversational agent initialized")
    
    def _initialize_tools(self):
        """Initialize tool registry."""
        logger.info("Initializing tools...")
        
        # Load metadata for source lookup
        metadata_path = Path("metadata.json")
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)
        else:
            metadata = {}
        
        # Create tools
        self.tool_registry = ToolRegistry()
        
        self.tool_registry.register(RetrievalTool(self.retriever))
        self.tool_registry.register(CalculatorTool())
        self.tool_registry.register(SourceLookupTool(metadata))
        self.tool_registry.register(DefinitionTool(self.retriever))
        
        # Register email tool (will work if SMTP credentials are configured)
        email_tool = EmailTool()
        self.tool_registry.register(email_tool)
        
        logger.info(f"✓ Tools initialized: {len(self.tool_registry.tools)} tools available")

    def generate_curriculum_plan(
        self,
        topics: list[str],
        grade_band: str = "K6-8",
        weeks: int | None = None,
        export_format: str = "pdf",
        output_path: str = "curriculum_plan",
    ) -> str:
        """
        Build a curriculum plan and export it in the requested format.

        Args:
            topics: List of climate/weather topics to cover.
            grade_band: Grade band label (e.g., K1-5, K6-8, K9-10, K11-12).
            weeks: Optional custom number of weeks/lessons.
            export_format: 'pdf', 'docx', or 'pptx'.
            output_path: Destination filepath (extension optional).

        Returns:
            Path to the generated file.
        """
        normalized_topics = [topic.strip() for topic in topics if topic.strip()]
        if not normalized_topics:
            raise ValueError("Provide at least one topic to generate a curriculum plan.")

        logger.info("Generating curriculum plan for grade band %s...", grade_band)
        plan = self.curriculum_generator.generate_from_topics(
            topics=normalized_topics,
            grade_band=grade_band,
            weeks=weeks,
        )
        output_file = CurriculumExporter.export(plan, export_format, output_path)
        logger.info("✓ Curriculum exported to %s", output_file)
        return output_file
    
    def query(
        self,
        question: str,
        difficulty_level: str = "intermediate",
        verbose: bool = False
    ) -> str:
        """
        Ask a single question.
        
        Args:
            question: User's question
            difficulty_level: Target difficulty (basic, intermediate, advanced)
            verbose: Show detailed information
            
        Returns:
            Agent's response
        """
        if verbose:
            logger.setLevel(logging.DEBUG)
        
        response = self.agent.chat(question, difficulty_level=difficulty_level)
        
        if verbose:
            logger.setLevel(logging.INFO)
        
        return response
    
    def interactive_mode(self):
        """
        Run in interactive chat mode.
        """
        print("\n" + "=" * 80)
        print("🌍 K-12 Climate & Weather SME Agent - Interactive Mode")
        print("=" * 80)
        print("\nWelcome! I'm your Climate & Weather expert assistant.")
        print("I can help you learn about climate change, weather patterns,")
        print("atmospheric science, and more!\n")
        print("Commands:")
        print("  /difficulty [level]  - Set difficulty (basic/intermediate/advanced)")
        print("  /reset               - Reset conversation")
        print("  /tools               - List available tools")
        print("  /use [tool] [params] - Use a tool directly")
        print("  /quit or /exit       - Exit the program")
        print("\nType your question or use a command:")
        print("=" * 80 + "\n")
        
        difficulty = "intermediate"
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.startswith('/'):
                    if user_input in ['/quit', '/exit']:
                        print("\n👋 Goodbye! Keep learning about our planet!")
                        break
                    
                    elif user_input == '/reset':
                        self.agent.reset_conversation()
                        print("✓ Conversation reset\n")
                        continue
                    
                    elif user_input == '/tools':
                        self._show_tools()
                        continue
                    
                    elif user_input.startswith('/difficulty'):
                        parts = user_input.split()
                        if len(parts) > 1:
                            difficulty = parts[1]
                            print(f"✓ Difficulty set to: {difficulty}\n")
                        else:
                            print(f"Current difficulty: {difficulty}\n")
                        continue
                    
                    elif user_input.startswith('/use'):
                        self._use_tool_command(user_input)
                        continue
                    
                    else:
                        print("Unknown command. Type /help for available commands.\n")
                        continue
                
                # Process normal query
                print("\n🤔 Thinking...\n")
                
                response = self.agent.chat(user_input, difficulty_level=difficulty)
                
                print(f"Agent: {response}\n")
                print("-" * 80 + "\n")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye! Keep learning about our planet!")
                break
            except Exception as e:
                logger.error(f"Error: {e}")
                print(f"\n❌ An error occurred: {e}\n")
    
    def _show_tools(self):
        """Show available tools."""
        if not self.enable_tools:
            print("Tools are not enabled.\n")
            return
        
        tools = self.tool_registry.list_tools()
        print("\n📦 Available Tools:")
        print("-" * 60)
        for tool in tools:
            print(f"\n{tool['name']}")
            print(f"  {tool['description']}")
            print(f"  Parameters: {', '.join(tool['required_params'])}")
        print("\n" + "-" * 60 + "\n")
    
    def _use_tool_command(self, command: str):
        """Execute tool from command."""
        parts = command.split(maxsplit=2)
        if len(parts) < 3:
            print("Usage: /use [tool_name] [parameters]\n")
            return
        
        tool_name = parts[1]
        params_str = parts[2]
        
        # Simple parameter parsing (key=value format)
        params = {}
        for param in params_str.split():
            if '=' in param:
                key, value = param.split('=', 1)
                params[key] = value
        
        result = self.tool_registry.execute_tool(tool_name, **params)
        
        if result.success:
            print(f"\n✓ Tool result:\n{json.dumps(result.result, indent=2)}\n")
        else:
            print(f"\n❌ Tool error: {result.error}\n")
    
    def demo_mode(self):
        """
        Run demonstration with sample queries.
        """
        print("\n" + "=" * 80)
        print("🌍 K-12 Climate & Weather SME Agent - Demo Mode")
        print("=" * 80)
        
        demo_queries = [
            ("What is climate change?", "basic"),
            ("How do hurricanes form?", "intermediate"),
            ("Explain the greenhouse effect", "intermediate"),
            ("What's the difference between weather and climate?", "basic"),
        ]
        
        for i, (query, difficulty) in enumerate(demo_queries, 1):
            print(f"\n\n{'='*80}")
            print(f"Demo Query {i}/{len(demo_queries)}")
            print(f"{'='*80}")
            print(f"\nQuery: {query}")
            print(f"Difficulty: {difficulty}")
            print(f"\n{'-'*80}")
            
            response = self.query(query, difficulty_level=difficulty)
            
            print(f"\nResponse:\n{response}")
            print(f"\n{'-'*80}")
            
            if i < len(demo_queries):
                input("\nPress Enter to continue to next query...")
        
        print("\n\n" + "=" * 80)
        print("Demo Complete!")
        print("=" * 80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="K-12 Climate & Weather SME Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python climate_sme_agent.py --interactive
  
  # Single query
  python climate_sme_agent.py --query "What causes rain?"
  
  # Demo mode
  python climate_sme_agent.py --demo
  
  # Use OpenAI
  python climate_sme_agent.py --interactive --llm-provider openai --llm-model gpt-3.5-turbo
  
  # Use Anthropic
  python climate_sme_agent.py --interactive --llm-provider anthropic --llm-model claude-3-sonnet-20240229
        """
    )
    
    parser.add_argument(
        '--interactive', '-i',
        action='store_true',
        help='Run in interactive chat mode'
    )
    
    parser.add_argument(
        '--demo', '-d',
        action='store_true',
        help='Run demonstration with sample queries'
    )
    
    parser.add_argument(
        '--query', '-q',
        type=str,
        help='Ask a single question'
    )
    
    parser.add_argument(
        '--difficulty',
        type=str,
        default='intermediate',
        choices=['basic', 'intermediate', 'advanced'],
        help='Difficulty level for responses'
    )
    
    parser.add_argument(
        '--vector-store',
        type=str,
        default='./vector_store',
        help='Path to vector store directory'
    )
    
    parser.add_argument(
        '--llm-provider',
        type=str,
        default='ollama',
        choices=['ollama', 'openai', 'anthropic', 'gemini'],
        help='LLM provider'
    )
    
    parser.add_argument(
        '--llm-model',
        type=str,
        help='LLM model name (auto-selected based on provider if not specified)'
    )
    
    parser.add_argument(
        '--no-tools',
        action='store_true',
        help='Disable tool usage'
    )
    
    parser.add_argument(
        '--no-memory',
        action='store_true',
        help='Disable conversation memory'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Verbose logging'
    )

    parser.add_argument(
        '--curriculum-topics',
        type=str,
        help='Comma-separated list of topics to generate a curriculum export'
    )

    parser.add_argument(
        '--curriculum-grade',
        type=str,
        default='K6-8',
        choices=['K1-5', 'K6-8', 'K9-10', 'K11-12'],
        help='Target grade band for curriculum export'
    )

    parser.add_argument(
        '--curriculum-format',
        type=str,
        default='pdf',
        choices=['pdf', 'docx', 'pptx'],
        help='Export format for the generated curriculum'
    )

    parser.add_argument(
        '--curriculum-weeks',
        type=int,
        default=0,
        help='Number of weeks/lessons (defaults to number of topics)'
    )

    parser.add_argument(
        '--curriculum-output',
        type=str,
        default='curriculum_plan',
        help='Output filename (extension optional)'
    )
    
    args = parser.parse_args()
    
    # Set default models based on provider if not specified
    if not args.llm_model:
        provider_defaults = {
            'ollama': 'llama3.2',
            'openai': 'gpt-3.5-turbo', 
            'anthropic': 'claude-3-sonnet-20240229',
            'gemini': 'gemini-2.5-flash'
        }
        args.llm_model = provider_defaults.get(args.llm_provider, 'llama3.2')
        logger.info(f"Using default model for {args.llm_provider}: {args.llm_model}")
    
    # Validate provider-model combinations
    valid_combinations = {
        'ollama': ['llama3.2', 'llama2', 'mistral', 'codellama'],
        'openai': ['gpt-3.5-turbo', 'gpt-4', 'gpt-4-turbo', 'gpt-4o'],
        'anthropic': ['claude-3-sonnet-20240229', 'claude-3-opus-20240229', 'claude-3-haiku-20240307'],
        'gemini': ['gemini-2.5-flash', 'gemini-2.5-flash-lite', 'gemini-2.0-flash']
    }
    
    if args.llm_provider in valid_combinations:
        if args.llm_model not in valid_combinations[args.llm_provider]:
            logger.warning(f"Model '{args.llm_model}' may not be compatible with provider '{args.llm_provider}'")
            logger.info(f"Recommended models for {args.llm_provider}: {', '.join(valid_combinations[args.llm_provider])}")
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Initialize agent
    try:
        agent = ClimateSMEAgent(
            vector_store_path=args.vector_store,
            llm_provider=args.llm_provider,
            llm_model=args.llm_model,
            enable_tools=not args.no_tools,
            enable_memory=not args.no_memory
        )
    except Exception as e:
        logger.error(f"Failed to initialize agent: {e}")
        if args.llm_provider == "openai" and "llama" in str(e).lower():
            logger.error("Tip: Use an OpenAI model like 'gpt-3.5-turbo' with --llm-model")
            logger.error("Example: python climate_sme_agent.py --llm-provider openai --llm-model gpt-3.5-turbo")
        elif args.llm_provider == "anthropic" and "llama" in str(e).lower():
            logger.error("Tip: Use an Anthropic model like 'claude-3-sonnet-20240229' with --llm-model")
            logger.error("Example: python climate_sme_agent.py --llm-provider anthropic --llm-model claude-3-sonnet-20240229")
        elif args.llm_provider == "gemini" and "llama" in str(e).lower():
            logger.error("Tip: Use a Gemini model like 'gemini-1.5-flash' with --llm-model")
            logger.error("Example: python climate_sme_agent.py --llm-provider gemini --llm-model gemini-1.5-flash")
            logger.error("Note: Set GEMINI_API_KEY environment variable for Gemini access")
        return 1

    if args.curriculum_topics:
        topics = [topic.strip() for topic in args.curriculum_topics.split(',') if topic.strip()]
        weeks = args.curriculum_weeks if args.curriculum_weeks > 0 else None
        try:
            output_file = agent.generate_curriculum_plan(
                topics=topics,
                grade_band=args.curriculum_grade,
                weeks=weeks,
                export_format=args.curriculum_format,
                output_path=args.curriculum_output,
            )
            print(f"\n📘 Curriculum exported to {output_file}\n")
            return 0
        except Exception as exc:
            logger.error(f"Failed to generate curriculum: {exc}")
            return 1
    
    # Run appropriate mode
    if args.interactive:
        agent.interactive_mode()
    elif args.demo:
        agent.demo_mode()
    elif args.query:
        response = agent.query(args.query, difficulty_level=args.difficulty, verbose=args.verbose)
        print(f"\n{response}\n")
    else:
        parser.print_help()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
