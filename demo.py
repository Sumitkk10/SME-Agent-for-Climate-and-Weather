"""
Demo Script for K-12 Climate & Weather SME Agent

This script demonstrates the complete system with sample queries.
Can run in two modes:
1. With LLM (requires Ollama or API key) - Full RAG responses
2. Without LLM - Shows retrieval and SME capabilities

Usage:
    python demo.py                    # Interactive demo
    python demo.py --no-llm           # Demo without LLM (retrieval only)
    python demo.py --quick            # Quick demo (3 queries)
"""

import sys
import argparse
import logging
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from src.indexing import HierarchicalRetriever, VectorStore
from src.sme import SMEAgent

logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def demo_retrieval_only(vector_store_path="./vector_store", quick=False):
    """
    Demo without LLM - shows retrieval and SME capabilities.
    """
    print("\n" + "=" * 80)
    print("🌍 K-12 Climate & Weather SME Agent - Retrieval Demo")
    print("=" * 80)
    print("\nLoading system...\n")
    
    # Load vector store
    try:
        vector_store = VectorStore.load(vector_store_path)
        retriever = HierarchicalRetriever(vector_store)
        logger.info(f"✓ Vector store loaded: {len(vector_store.chunks)} chunks")
    except Exception as e:
        print(f"❌ Error loading vector store: {e}")
        print("\nPlease run 'python build_index.py' first to create the vector store.")
        return 1
    
    # Create SME agent (uses extraction-based responses, no LLM)
    sme = SMEAgent(retriever)
    logger.info("✓ SME Agent initialized (extraction-based mode)")
    
    # Demo queries
    demo_queries = [
        ("What is climate change?", "basic"),
        ("How do hurricanes form?", "intermediate"),
        ("Explain the greenhouse effect", "intermediate"),
        ("What's the difference between weather and climate?", "basic"),
        ("What causes rain?", "basic"),
    ]
    
    if quick:
        demo_queries = demo_queries[:3]
    
    print("\n" + "=" * 80)
    print("Running Demo Queries")
    print("=" * 80)
    print(f"\nNote: This demo shows retrieval and SME capabilities.")
    print("For full conversational AI responses, install Ollama and use:")
    print("  python climate_sme_agent.py --interactive\n")
    
    for i, (query, difficulty) in enumerate(demo_queries, 1):
        print(f"\n{'='*80}")
        print(f"Query {i}/{len(demo_queries)}")
        print(f"{'='*80}\n")
        print(f"Question: {query}")
        print(f"Difficulty: {difficulty}")
        print(f"\n{'-'*80}\n")
        
        # Get response from SME
        response = sme.answer_question(query, target_difficulty=difficulty, top_k=3)
        
        # Display response
        print(response)
        
        if i < len(demo_queries):
            input("\n👉 Press Enter to continue to next query...")
    
    print("\n" + "=" * 80)
    print("Demo Complete!")
    print("=" * 80)
    print("\n✨ Next Steps:")
    print("1. Install Ollama from https://ollama.ai")
    print("2. Run: ollama pull llama3.2")
    print("3. Try: python climate_sme_agent.py --interactive")
    print("\nFor full documentation, see STEPS_D-I_GUIDE.md\n")
    
    return 0


def demo_with_llm(quick=False):
    """
    Demo with LLM - full conversational agent.
    """
    print("\n" + "=" * 80)
    print("🌍 K-12 Climate & Weather SME Agent - Full Demo")
    print("=" * 80)
    print("\nInitializing complete system with LLM...\n")
    
    try:
        from climate_sme_agent import ClimateSMEAgent
        
        agent = ClimateSMEAgent(
            vector_store_path="./vector_store",
            llm_provider="ollama",
            llm_model="llama3.2",
            enable_tools=True,
            enable_memory=True
        )
        
        logger.info("✓ Complete system initialized")
        
    except Exception as e:
        print(f"❌ Error initializing agent: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure Ollama is installed and running")
        print("2. Run: ollama pull llama3.2")
        print("3. Or try --no-llm flag for retrieval-only demo")
        return 1
    
    # Demo queries
    demo_queries = [
        ("Hello! I'm a 7th grader learning about climate.", "basic"),
        ("What causes hurricanes?", "intermediate"),
        ("Can you explain more about how they get their energy?", "intermediate"),
    ]
    
    if quick:
        demo_queries = demo_queries[:2]
    
    print("\n" + "=" * 80)
    print("Running Conversational Demo")
    print("=" * 80)
    print("\nThis demo shows:")
    print("• Conversational memory (context from previous turns)")
    print("• Difficulty-aware responses")
    print("• Source citation")
    print("• Multi-step reasoning\n")
    
    for i, (query, difficulty) in enumerate(demo_queries, 1):
        print(f"\n{'='*80}")
        print(f"Turn {i}/{len(demo_queries)}")
        print(f"{'='*80}\n")
        print(f"User: {query}\n")
        
        response = agent.query(query, difficulty_level=difficulty)
        
        print(f"Agent: {response}\n")
        print(f"{'-'*80}")
        
        if i < len(demo_queries):
            input("\n👉 Press Enter to continue...")
    
    print("\n" + "=" * 80)
    print("Demo Complete!")
    print("=" * 80)
    print("\n✨ Try Interactive Mode:")
    print("  python climate_sme_agent.py --interactive")
    print("\nFor full documentation, see STEPS_D-I_GUIDE.md\n")
    
    return 0


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Demo script for K-12 Climate & Weather SME Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--no-llm',
        action='store_true',
        help='Run without LLM (retrieval-only demo)'
    )
    
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Quick demo with fewer queries'
    )
    
    parser.add_argument(
        '--vector-store',
        type=str,
        default='./vector_store',
        help='Path to vector store directory'
    )
    
    args = parser.parse_args()
    
    if args.no_llm:
        return demo_retrieval_only(args.vector_store, args.quick)
    else:
        return demo_with_llm(args.quick)


if __name__ == "__main__":
    sys.exit(main())
