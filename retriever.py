import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from embeddings import EMBEDDING_MODEL
 
 
def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    """
    Build a FAISS index for fast similarity search.
    
    NLP Concept: FAISS (Facebook AI Similarity Search) stores all
    chunk vectors and lets us find the most similar ones to a query
    in milliseconds — even with millions of vectors.
    
    We use IndexFlatL2 which does exact L2 (Euclidean) distance search.
    
    Args:
        embeddings: numpy array of shape (num_chunks, embedding_dim)
    
    Returns:
        FAISS index ready for search
    """
    dimension = embeddings.shape[1]  # 384 for MiniLM
    index = faiss.IndexFlatL2(dimension)
 
    # FAISS requires float32
    embeddings_f32 = embeddings.astype(np.float32)
    index.add(embeddings_f32)
 
    print(f"FAISS index built with {index.ntotal} vectors (dim={dimension})")
    return index
 
 
def retrieve_relevant_chunks(
    query: str,
    chunks: list[dict],
    index: faiss.IndexFlatL2,
    model: SentenceTransformer,
    top_k: int = 5
) -> list[dict]:
    """
    Find the most relevant chunks for a user query.
    
    NLP Concept: Semantic Search Pipeline:
    1. Embed the query into a vector using same model
    2. Search FAISS index for nearest vectors (most similar chunks)
    3. Return those chunks as context for the LLM
    
    Args:
        query: User's question
        chunks: All chunks from the PDF
        index: FAISS index
        model: SentenceTransformer model
        top_k: Number of top relevant chunks to return
    
    Returns:
        List of most relevant chunk dicts
    """
    # Step 1: Embed the query
    query_embedding = model.encode([query], convert_to_numpy=True).astype(np.float32)
 
    # Step 2: Search FAISS
    distances, indices = index.search(query_embedding, top_k)
 
    # Step 3: Return matching chunks with their similarity scores
    results = []
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        if idx < len(chunks):
            chunk = chunks[idx].copy()
            chunk["similarity_score"] = float(1 / (1 + dist))  # Convert distance to score
            chunk["rank"] = rank + 1
            results.append(chunk)
 
    return results
 
 
def build_context(relevant_chunks: list[dict], max_words: int = 1500) -> str:
    """
    Combine top relevant chunks into a single context string for the LLM.
    
    Args:
        relevant_chunks: List of retrieved chunks
        max_words: Limit context size to avoid token overflow
    
    Returns:
        Combined context string
    """
    context_parts = []
    total_words = 0
 
    for chunk in relevant_chunks:
        words = chunk["text"].split()
        if total_words + len(words) > max_words:
            break
        context_parts.append(chunk["text"])
        total_words += len(words)
 
    return "\n\n---\n\n".join(context_parts)