import fitz  # PyMuPDF
import re
import os
from typing import List, Dict

 
 
def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")
 
    doc = fitz.open(pdf_path)
    full_text = ""
 
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        full_text += f"\n[Page {page_num + 1}]\n{text}"
 
    doc.close()
    return full_text
 
 
def clean_text(text: str) -> str:
    """Clean extracted text — remove extra spaces, fix newlines."""
    # Remove multiple blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove trailing spaces on each line
    text = "\n".join(line.rstrip() for line in text.splitlines())
    # Remove non-ASCII junk characters
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    return text.strip()
 
 
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[dict]:
    """
    Split text into overlapping chunks for better retrieval.
    
    NLP Concept: Chunking with overlap ensures context is not lost
    at chunk boundaries — a key technique in RAG (Retrieval Augmented Generation).
    
    Args:
        text: Full extracted text
        chunk_size: Number of words per chunk
        overlap: Number of words to overlap between chunks
    
    Returns:
        List of dicts with chunk text and metadata
    """
    words = text.split()
    chunks = []
    start = 0
    chunk_id = 0
 
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
 
        chunks.append({
            "chunk_id": chunk_id,
            "text": chunk_text,
            "word_count": len(chunk_words),
            "start_word": start,
            "end_word": end
        })
 
        chunk_id += 1
        start += chunk_size - overlap  # Move forward with overlap
 
    return chunks
 
 
def process_pdf(pdf_path: str, chunk_size: int = 500, overlap: int = 100) -> list[dict]:
    """Full pipeline: extract → clean → chunk."""
    print(f"Extracting text from: {pdf_path}")
    raw_text = extract_text_from_pdf(pdf_path)
 
    print("Cleaning text...")
    cleaned = clean_text(raw_text)
 
    print(f"Chunking text (chunk_size={chunk_size}, overlap={overlap})...")
    chunks = chunk_text(cleaned, chunk_size, overlap)
 
    print(f"Done! Created {len(chunks)} chunks from the PDF.")
    return chunks
 
 
if __name__ == "__main__":
    chunks = process_pdf("data/medical_book.pdf")
    print(f"\nSample chunk:\n{chunks[0]['text'][:300]}")