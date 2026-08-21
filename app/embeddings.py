from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np

embedder = None

def get_embedder() -> SentenceTransformer:
    global embedder
    if embedder is None:
        # Using a small and fast model ideal for local RAG embeddings
        embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    return embedder

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embeds a list of strings and returns their vectors."""
    model = get_embedder()
    # normalize_embeddings=True is recommended for cosine similarity
    embeddings = model.encode(texts, normalize_embeddings=True)
    return embeddings.tolist()

def embed_query(text: str) -> List[float]:
    """Embeds a single query string."""
    return embed_texts([text])[0]
