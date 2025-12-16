"""
Utility script to visualize and analyze the chunk hierarchy.
Helps understand the parent-child relationships and chunk distribution.
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, Any, List
import sys


def load_chunks(chunks_file: str) -> List[Dict[str, Any]]:
    """Load chunks from JSON file."""
    with open(chunks_file, 'r') as f:
        return json.load(f)


def analyze_chunk_hierarchy(chunks: List[Dict[str, Any]]):
    """Analyze and print statistics about the chunk hierarchy."""
    
    # Count by type
    type_counts = defaultdict(int)
    type_tokens = defaultdict(int)
    
    # Track parent-child relationships
    parent_to_children = defaultdict(list)
    
    # Track by source document
    doc_chunks = defaultdict(lambda: defaultdict(int))
    
    for chunk in chunks:
        chunk_type = chunk['chunk_type']
        type_counts[chunk_type] += 1
        type_tokens[chunk_type] += chunk['token_count']
        
        # Track parent-child
        parent_id = chunk.get('parent_id')
        if parent_id:
            parent_to_children[parent_id].append(chunk['id'])
        
        # Track by document
        source_doc = chunk['metadata'].get('source_document', 'unknown')
        doc_chunks[source_doc][chunk_type] += 1
    
    print("\n" + "=" * 80)
    print("CHUNK HIERARCHY ANALYSIS")
    print("=" * 80)
    
    # Overall statistics
    print(f"\nTotal Chunks: {len(chunks)}")
    print("\nBreakdown by Type:")
    for chunk_type in ['parent', 'child', 'grandchild']:
        count = type_counts[chunk_type]
        tokens = type_tokens[chunk_type]
        avg_tokens = tokens / count if count > 0 else 0
        print(f"  {chunk_type.capitalize():12s}: {count:5d} chunks | "
              f"Avg tokens: {avg_tokens:6.1f} | Total tokens: {tokens:8d}")
    
    # Parent-child statistics
    print("\nParent-Child Relationships:")
    parent_children_counts = [len(children) for children in parent_to_children.values()]
    if parent_children_counts:
        avg_children = sum(parent_children_counts) / len(parent_children_counts)
        min_children = min(parent_children_counts)
        max_children = max(parent_children_counts)
        print(f"  Average children per parent: {avg_children:.2f}")
        print(f"  Min children per parent: {min_children}")
        print(f"  Max children per parent: {max_children}")
    
    # Document statistics
    print(f"\nChunks by Source Document ({len(doc_chunks)} documents):")
    sorted_docs = sorted(doc_chunks.items(), key=lambda x: sum(x[1].values()), reverse=True)
    
    for doc, counts in sorted_docs[:10]:  # Show top 10
        total = sum(counts.values())
        print(f"\n  {doc}")
        print(f"    Total: {total}")
        for chunk_type in ['parent', 'child', 'grandchild']:
            if counts[chunk_type] > 0:
                print(f"      {chunk_type}: {counts[chunk_type]}")
    
    if len(sorted_docs) > 10:
        print(f"\n  ... and {len(sorted_docs) - 10} more documents")


def visualize_sample_hierarchy(chunks: List[Dict[str, Any]], num_samples: int = 3):
    """Visualize sample parent-child-grandchild relationships."""
    
    # Organize chunks by type
    parents = [c for c in chunks if c['chunk_type'] == 'parent']
    
    if not parents:
        print("\nNo parent chunks found.")
        return
    
    print("\n" + "=" * 80)
    print(f"SAMPLE HIERARCHIES (showing {min(num_samples, len(parents))} examples)")
    print("=" * 80)
    
    # Show first N parent hierarchies
    chunk_by_id = {c['id']: c for c in chunks}
    
    for i, parent in enumerate(parents[:num_samples]):
        print(f"\n{'─' * 80}")
        print(f"HIERARCHY {i + 1}")
        print(f"{'─' * 80}")
        
        # Show parent
        print(f"\n📄 PARENT [{parent['id'][:8]}...]")
        print(f"   Tokens: {parent['token_count']}")
        print(f"   Source: {parent['metadata'].get('source_document', 'unknown')}")
        print(f"   Subject: {parent['metadata'].get('subject', 'N/A')}")
        print(f"   Text preview: {parent['text'][:150]}...")
        
        # Find children
        children = [c for c in chunks if c.get('parent_id') == parent['id'] and c['chunk_type'] == 'child']
        print(f"\n   └── {len(children)} CHILD chunks")
        
        # Show first 2 children with their grandchildren
        for j, child in enumerate(children[:2]):
            print(f"\n      ├── CHILD {j + 1} [{child['id'][:8]}...]")
            print(f"      │   Tokens: {child['token_count']}")
            print(f"      │   Text preview: {child['text'][:100]}...")
            
            # Find grandchildren
            grandchildren = [c for c in chunks if c.get('parent_id') == child['id'] and c['chunk_type'] == 'grandchild']
            print(f"      │   └── {len(grandchildren)} GRANDCHILD chunks")
            
            # Show first 2 grandchildren
            for k, gc in enumerate(grandchildren[:2]):
                prefix = "      │       " if k < len(grandchildren[:2]) - 1 else "      │       "
                last_prefix = "├──" if k < len(grandchildren[:2]) - 1 else "└──"
                print(f"      │       {last_prefix} GRANDCHILD {k + 1} [{gc['id'][:8]}...]")
                print(f"      │           Tokens: {gc['token_count']}")
                print(f"      │           Text: {gc['text'][:80]}...")
            
            if len(grandchildren) > 2:
                print(f"      │           ... and {len(grandchildren) - 2} more grandchildren")
        
        if len(children) > 2:
            print(f"\n      └── ... and {len(children) - 2} more children")


def export_hierarchy_stats(chunks: List[Dict[str, Any]], output_file: str):
    """Export detailed statistics to a JSON file."""
    
    stats = {
        'total_chunks': len(chunks),
        'by_type': {},
        'by_document': {},
        'hierarchy_depth': 3,  # parent -> child -> grandchild
    }
    
    # Count by type
    for chunk_type in ['parent', 'child', 'grandchild']:
        type_chunks = [c for c in chunks if c['chunk_type'] == chunk_type]
        stats['by_type'][chunk_type] = {
            'count': len(type_chunks),
            'avg_tokens': sum(c['token_count'] for c in type_chunks) / len(type_chunks) if type_chunks else 0,
            'min_tokens': min(c['token_count'] for c in type_chunks) if type_chunks else 0,
            'max_tokens': max(c['token_count'] for c in type_chunks) if type_chunks else 0,
        }
    
    # Count by document
    doc_chunks = defaultdict(lambda: defaultdict(int))
    for chunk in chunks:
        source_doc = chunk['metadata'].get('source_document', 'unknown')
        doc_chunks[source_doc][chunk['chunk_type']] += 1
    
    stats['by_document'] = dict(doc_chunks)
    
    # Save
    with open(output_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\nDetailed statistics exported to: {output_file}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Analyze and visualize chunk hierarchy"
    )
    parser.add_argument(
        '--chunks-file',
        type=str,
        default='chunks_output.json',
        help='Path to chunks JSON file (default: chunks_output.json)'
    )
    parser.add_argument(
        '--samples',
        type=int,
        default=3,
        help='Number of sample hierarchies to visualize (default: 3)'
    )
    parser.add_argument(
        '--export-stats',
        type=str,
        help='Export detailed statistics to JSON file'
    )
    parser.add_argument(
        '--no-visualization',
        action='store_true',
        help='Skip hierarchy visualization'
    )
    
    args = parser.parse_args()
    
    # Load chunks
    chunks_file = Path(args.chunks_file)
    if not chunks_file.exists():
        print(f"Error: Chunks file not found: {chunks_file}")
        print("Run 'python build_index.py' first to generate chunks.")
        sys.exit(1)
    
    print(f"Loading chunks from {chunks_file}...")
    chunks = load_chunks(str(chunks_file))
    print(f"Loaded {len(chunks)} chunks")
    
    # Analyze
    analyze_chunk_hierarchy(chunks)
    
    # Visualize
    if not args.no_visualization:
        visualize_sample_hierarchy(chunks, num_samples=args.samples)
    
    # Export
    if args.export_stats:
        export_hierarchy_stats(chunks, args.export_stats)
    
    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()
