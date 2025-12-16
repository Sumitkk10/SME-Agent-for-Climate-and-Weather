"""
Document preprocessing utilities for handling various file formats.
Supports PDF, TXT, DOCX, and PPTX files.
"""

import os
import re
import logging
from pathlib import Path
from collections import OrderedDict
from typing import Any, Dict, List, Tuple

import fitz  # PyMuPDF
from docx import Document
from pptx import Presentation

class DocumentPreprocessor:
    """
    Handles extraction of text from various document formats.
    """
    
    def __init__(self):
        """Initialize the document preprocessor."""
        self.supported_formats = {'.pdf', '.txt', '.docx', '.pptx'}
        self.non_informative_patterns = [
            r"^\s*table\s+\d+",
            r"^\s*figure\s+\d+",
            r"^\s*page\s+\d+",
            r"all rights reserved",
            r"copyright",
            r"^\s*appendix\s+[a-z0-9]+",
            r"^\s*references?$",
        ]
        self.stopwords = {
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
            "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
            "to", "was", "were", "will", "with", "this", "these", "those",
            "we", "you", "your", "but", "or", "about", "can"
        }
        
    def extract_text(self, file_path: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Extract text from a document file.
        
        Args:
            file_path: Path to the document file
            metadata: Optional metadata dict from metadata.json
            
        Returns:
            Dictionary containing:
                - text: Cleaned text content
                - raw_text: Original extracted text
                - tokens: Tokenized representation of cleaned text
                - file_path: Original file path
                - metadata: Document metadata
                - success: Boolean indicating success
                - error: Error message if any
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            return {
                'text': '',
                'raw_text': '',
                'tokens': [],
                'file_path': str(file_path),
                'metadata': metadata or {},
                'success': False,
                'error': 'File not found'
            }
        
        suffix = file_path.suffix.lower()
        
        if suffix not in self.supported_formats:
            return {
                'text': '',
                'raw_text': '',
                'tokens': [],
                'file_path': str(file_path),
                'metadata': metadata or {},
                'success': False,
                'error': f'Unsupported format: {suffix}'
            }
        
        try:
            if suffix == '.pdf':
                text = self._extract_from_pdf(file_path)
            elif suffix == '.txt':
                text = self._extract_from_txt(file_path)
            elif suffix == '.docx':
                text = self._extract_from_docx(file_path)
            elif suffix == '.pptx':
                text = self._extract_from_pptx(file_path)
            else:
                text = ''
            
            cleaned_text, tokens = self._preprocess_text(text)

            return {
                'text': cleaned_text,
                'raw_text': text,
                'tokens': tokens,
                'file_path': str(file_path),
                'metadata': metadata or {},
                'success': True,
                'error': None
            }
            
        except Exception as e:
            return {
                'text': '',
                'raw_text': '',
                'tokens': [],
                'file_path': str(file_path),
                'metadata': metadata or {},
                'success': False,
                'error': str(e)
            }
    
    def _extract_from_pdf(self, file_path: Path) -> str:
        """Extract text from PDF file using PyMuPDF."""
        if fitz is None:
            raise ImportError("PyMuPDF (fitz) is not installed. Install with: pip install PyMuPDF")
        
        text_parts = []
        with fitz.open(file_path) as doc:
            for page_num, page in enumerate(doc, 1):
                page_text = page.get_text()
                if page_text.strip():
                    # Add page marker for better context preservation
                    text_parts.append(f"\n--- Page {page_num} ---\n{page_text}")
        
        return "\n".join(text_parts)
    
    def _extract_from_txt(self, file_path: Path) -> str:
        """Extract text from TXT file."""
        encodings = ['utf-8', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        
        # If all encodings fail, read as binary and decode with errors='ignore'
        with open(file_path, 'rb') as f:
            return f.read().decode('utf-8', errors='ignore')
    
    def _extract_from_docx(self, file_path: Path) -> str:
        """Extract text from DOCX file."""
        if Document is None:
            raise ImportError("python-docx is not installed. Install with: pip install python-docx")
        
        doc = Document(file_path)
        text_parts = []
        
        # Extract from paragraphs
        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)
        
        # Extract from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = ' | '.join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    text_parts.append(row_text)
        
        return "\n\n".join(text_parts)
    
    def _extract_from_pptx(self, file_path: Path) -> str:
        """Extract text from PPTX file."""
        if Presentation is None:
            raise ImportError("python-pptx is not installed. Install with: pip install python-pptx")
        
        prs = Presentation(file_path)
        text_parts = []
        
        for slide_num, slide in enumerate(prs.slides, 1):
            slide_text = []
            slide_text.append(f"\n--- Slide {slide_num} ---\n")
            
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_text.append(shape.text)
                
                # Handle tables in slides
                if shape.has_table:
                    table = shape.table
                    for row in table.rows:
                        row_text = ' | '.join(cell.text.strip() for cell in row.cells if cell.text.strip())
                        if row_text:
                            slide_text.append(row_text)
            
            if len(slide_text) > 1:  # More than just the slide marker
                text_parts.extend(slide_text)
        
        return "\n\n".join(text_parts)
    
    def process_directory(self, directory_path: str, metadata_dict: Dict[str, Any] = None) -> list:
        """
        Process all supported documents in a directory.
        
        Args:
            directory_path: Path to the directory containing documents
            metadata_dict: Dictionary mapping file paths to metadata
            
        Returns:
            List of document dictionaries with extracted text and metadata
        """
        directory_path = Path(directory_path)
        documents = []
        
        if not directory_path.exists():
            return documents
        
        # Process files recursively
        for file_path in directory_path.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_formats:
                # Get relative path for metadata lookup
                rel_path = str(file_path.relative_to(directory_path.parent))
                
                # Get metadata if available
                file_metadata = None
                if metadata_dict:
                    file_metadata = metadata_dict.get(rel_path)
                
                # Extract text
                doc = self.extract_text(str(file_path), file_metadata)
                if doc['success']:
                    documents.append(doc)
        return documents

    # ------------------------------------------------------------------ #
    # Internal preprocessing helpers
    # ------------------------------------------------------------------ #

    def _preprocess_text(self, text: str) -> Tuple[str, List[str]]:
        """Apply normalization, deduplication, and tokenization."""
        normalized = self._normalize_whitespace(text)
        if not normalized:
            return "", []

        lowered = normalized.lower()
        sentences = self._split_sentences(lowered)
        informative_sentences = [
            sentence for sentence in sentences if not self._is_non_informative(sentence)
        ]
        deduplicated = self._deduplicate(informative_sentences)
        cleaned_text = " ".join(deduplicated)
        tokens = self._tokenize(cleaned_text)
        return cleaned_text, tokens

    def _normalize_whitespace(self, text: str) -> str:
        """Collapse consecutive whitespace into single spaces."""
        return re.sub(r"\s+", " ", text).strip()

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences using punctuation and newlines."""
        sentences = re.split(r'(?<=[.!?])\s+|\n+', text)
        return [sentence.strip() for sentence in sentences if sentence and sentence.strip()]

    def _is_non_informative(self, sentence: str) -> bool:
        """Detect boilerplate or non-informative sentences."""
        if len(sentence) < 3:
            return True

        numeric_ratio = sum(char.isdigit() for char in sentence) / max(len(sentence), 1)
        if numeric_ratio > 0.6:
            return True

        if sentence.replace(' ', '') == '':
            return True

        tokens = sentence.split()
        if tokens and all(token in self.stopwords for token in tokens):
            return True

        for pattern in self.non_informative_patterns:
            if re.search(pattern, sentence):
                return True
        return False

    def _deduplicate(self, sentences: List[str]) -> List[str]:
        """Remove duplicate sentences while preserving order."""
        ordered = OrderedDict()
        for sentence in sentences:
            if sentence not in ordered:
                ordered[sentence] = None
        return list(ordered.keys())

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into informative word tokens."""
        tokens = re.findall(r"[a-z0-9']+", text)
        return [token for token in tokens if token not in self.stopwords and len(token) > 2]


if __name__ == "__main__":
    # Test the preprocessor
    import json
    
    preprocessor = DocumentPreprocessor()
    
    # Load metadata
    metadata_path = Path(__file__).parent.parent / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    else:
        metadata = {}
    
    # Process data directory
    data_dir = Path(__file__).parent.parent / "data"
    documents = preprocessor.process_directory(str(data_dir), metadata)
    
    print(f"\nProcessed {len(documents)} documents:")
    for doc in documents[:3]:  # Show first 3
        print(f"\n- {Path(doc['file_path']).name}")
        print(f"  Success: {doc['success']}")
        print(f"  Text length: {len(doc['text'])} characters")
        if doc['metadata']:
            print(f"  Subject: {doc['metadata'].get('subject', 'N/A')}")
