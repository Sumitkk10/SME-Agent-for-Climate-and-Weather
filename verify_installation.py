#!/usr/bin/env python3
"""
Installation verification script.
Tests that all required dependencies are properly installed.
"""

import sys
from pathlib import Path

def test_imports():
    """Test that all required libraries can be imported."""
    print("Testing imports...")
    print("-" * 60)
    
    required_imports = {
        'Basic Python': ['json', 'pathlib', 'logging', 'argparse'],
        'Document Processing': ['fitz', 'docx', 'pptx'],
        'Text Processing': ['langchain_text_splitters', 'tiktoken'],
        'Embeddings': ['sentence_transformers'],
        'Vector Store': ['faiss', 'numpy'],
        'Optional': ['langchain_experimental'],
    }
    
    all_success = True
    results = {}
    
    for category, modules in required_imports.items():
        print(f"\n{category}:")
        results[category] = {}
        
        for module in modules:
            try:
                __import__(module)
                print(f"  ✓ {module}")
                results[category][module] = True
            except ImportError as e:
                print(f"  ✗ {module} - {str(e)}")
                results[category][module] = False
                if category != 'Optional':
                    all_success = False
    
    return all_success, results


def test_files():
    """Test that all required files are present."""
    print("\n" + "=" * 60)
    print("Testing file structure...")
    print("-" * 60)
    
    base_dir = Path(__file__).parent
    
    required_files = {
        'Core Scripts': [
            'build_index.py',
            'query_index.py',
            'analyze_chunks.py',
        ],
        'Source Modules': [
            'src/__init__.py',
            'src/preprocessing.py',
            'src/chunking.py',
            'src/indexing.py',
            'src/config.py',
        ],
        'Configuration': [
            'requirements.txt',
            'metadata.json',
        ],
    }
    
    all_present = True
    
    for category, files in required_files.items():
        print(f"\n{category}:")
        for file_path in files:
            full_path = base_dir / file_path
            if full_path.exists():
                print(f"  ✓ {file_path}")
            else:
                print(f"  ✗ {file_path} - NOT FOUND")
                all_present = False
    
    return all_present


def test_data_directory():
    """Test that data directory exists and contains files."""
    print("\n" + "=" * 60)
    print("Testing data directory...")
    print("-" * 60)
    
    base_dir = Path(__file__).parent
    data_dir = base_dir / "data"
    
    if not data_dir.exists():
        print("  ✗ data/ directory not found")
        return False
    
    print(f"  ✓ data/ directory exists")
    
    # Count files
    pdf_files = list(data_dir.glob("**/*.pdf"))
    txt_files = list(data_dir.glob("**/*.txt"))
    
    print(f"  - PDF files: {len(pdf_files)}")
    print(f"  - TXT files: {len(txt_files)}")
    
    if len(pdf_files) + len(txt_files) == 0:
        print("  ⚠ Warning: No PDF or TXT files found in data/")
        return False
    
    return True


def main():
    """Run all verification tests."""
    print("=" * 60)
    print("INSTALLATION VERIFICATION")
    print("=" * 60)
    
    # Test imports
    imports_ok, import_results = test_imports()
    
    # Test files
    files_ok = test_files()
    
    # Test data
    data_ok = test_data_directory()
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    if imports_ok:
        print("✓ All required dependencies installed")
    else:
        print("✗ Some dependencies are missing")
        print("\nTo install missing dependencies, run:")
        print("  pip install -r requirements.txt")
    
    if files_ok:
        print("✓ All required files present")
    else:
        print("✗ Some required files are missing")
    
    if data_ok:
        print("✓ Data directory configured")
    else:
        print("⚠ Data directory needs attention")
    
    if imports_ok and files_ok and data_ok:
        print("\n" + "=" * 60)
        print("✓ INSTALLATION VERIFIED - READY TO USE!")
        print("=" * 60)
        print("\nNext steps:")
        print("  1. Run: python build_index.py")
        print("  2. Run: python query_index.py --interactive")
        print("\nFor detailed instructions, see QUICKSTART.md")
        return 0
    else:
        print("\n" + "=" * 60)
        print("✗ INSTALLATION INCOMPLETE")
        print("=" * 60)
        print("\nPlease resolve the issues above before proceeding.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
