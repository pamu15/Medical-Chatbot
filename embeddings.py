import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

# NLP Model: all-MiniLM-L6-v2 is a lightweight but powerful sentence embedding model
# It converts text into 384-dimensional vectors capturing semantic meaning
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDINGS_FILE = "data/embeddings.pkl"


def load_embedding_model() -> SentenceTransformer:
    """Load the sentence transformer model."""
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    return model


def create_embeddings(chunks: list[dict], model: SentenceTransformer) -> np.ndarray:
    """
    Create vector embeddings for each chunk.
    
    NLP Concept: Embeddings convert text into numeric vectors.
    Similar meaning = similar vectors = closer in vector space.
    This is how semantic search works — not keyword matching,
    but meaning matching.
    
    Args:
        chunks: List of chunk dicts from extract.py
        model: SentenceTransformer model
    
    Returns:
        numpy array of shape (num_chunks, 384)
    """
    texts = [chunk["text"] for chunk in chunks]
    print(f"Creating embeddings for {len(texts)} chunks...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print(f"Embeddings shape: {embeddings.shape}")
    return embeddings


def save_embeddings(chunks: list[dict], embeddings: np.ndarray, filepath: str = EMBEDDINGS_FILE):
    """Save chunks and their embeddings to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    data = {"chunks": chunks, "embeddings": embeddings}
    with open(filepath, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved embeddings to: {filepath}")


def load_embeddings(filepath: str = EMBEDDINGS_FILE) -> tuple[list[dict], np.ndarray]:
    """Load saved chunks and embeddings from disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Embeddings file not found at {filepath}.\n"
            "Please run: python setup.py first to process your PDF."
        )
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    print(f"Loaded {len(data['chunks'])} chunks with embeddings.")
    return data["chunks"], data["embeddings"]


def build_and_save_embeddings(chunks: list[dict]) -> tuple[list[dict], np.ndarray]:
    """Full pipeline: load model → create embeddings → save."""
    model = load_embedding_model()
    embeddings = create_embeddings(chunks, model)
    save_embeddings(chunks, embeddings)
    return chunks, embeddings