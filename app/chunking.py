import uuid
import re
from typing import Literal, List
from sentence_transformers import SentenceTransformer
import numpy as np
from app.schemas import Chunk

# Pre-load embedding model for semantic chunking (or use the existing embeddings.py later)
# Using a small, fast model for chunk boundary detection
chunking_embedder = None 

def get_embedder():
    global chunking_embedder
    if chunking_embedder is None:
        chunking_embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    return chunking_embedder

def _cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def fixed_size_chunking(text: str, source: str, chunk_size: int = 500, overlap: int = 50) -> List[Chunk]:
    chunks = []
    words = text.split()
    for i in range(0, len(words), chunk_size - overlap):
        chunk_text = " ".join(words[i:i + chunk_size])
        if chunk_text.strip():
            chunks.append(Chunk(
                id=str(uuid.uuid4()),
                text=chunk_text,
                source=source,
                strategy="fixed"
            ))
    return chunks

def recursive_structure_chunking(text: str, source: str, max_len: int = 500) -> List[Chunk]:
    # Splits by paragraphs first, then sentences if a paragraph is too long
    chunks = []
    paragraphs = text.split('\n\n')
    
    current_chunk_words = []
    
    for p in paragraphs:
        p_words = p.split()
        if len(current_chunk_words) + len(p_words) <= max_len:
            current_chunk_words.extend(p_words)
        else:
            if current_chunk_words:
                chunks.append(Chunk(
                    id=str(uuid.uuid4()),
                    text=" ".join(current_chunk_words),
                    source=source,
                    strategy="recursive"
                ))
            # If a single paragraph is longer than max_len, split by sentences
            if len(p_words) > max_len:
                sentences = re.split(r'(?<=[.!?]) +', p)
                temp_sentence_words = []
                for s in sentences:
                    s_words = s.split()
                    if len(temp_sentence_words) + len(s_words) <= max_len:
                        temp_sentence_words.extend(s_words)
                    else:
                        if temp_sentence_words:
                            chunks.append(Chunk(
                                id=str(uuid.uuid4()),
                                text=" ".join(temp_sentence_words),
                                source=source,
                                strategy="recursive"
                            ))
                            temp_sentence_words = s_words
                        else:
                            # Sentence itself is longer than max_len, force split
                            temp_sentence_words = s_words[:max_len]
                            chunks.append(Chunk(
                                id=str(uuid.uuid4()),
                                text=" ".join(temp_sentence_words),
                                source=source,
                                strategy="recursive"
                            ))
                            temp_sentence_words = s_words[max_len:]
                current_chunk_words = temp_sentence_words
            else:
                current_chunk_words = p_words
                
    if current_chunk_words:
        chunks.append(Chunk(
            id=str(uuid.uuid4()),
            text=" ".join(current_chunk_words),
            source=source,
            strategy="recursive"
        ))
        
    return chunks

def semantic_chunking(text: str, source: str, similarity_threshold: float = 0.5) -> List[Chunk]:
    # Splits on significant semantic shifts between sentences
    chunks = []
    sentences = re.split(r'(?<=[.!?]) +', text.strip())
    
    if not sentences or not sentences[0]:
        return chunks
        
    embedder = get_embedder()
    embeddings = embedder.encode(sentences)
    
    current_chunk = [sentences[0]]
    
    for i in range(1, len(sentences)):
        sim = _cosine_similarity(embeddings[i-1], embeddings[i])
        
        if sim >= similarity_threshold:
            current_chunk.append(sentences[i])
        else:
            chunks.append(Chunk(
                id=str(uuid.uuid4()),
                text=" ".join(current_chunk),
                source=source,
                strategy="semantic"
            ))
            current_chunk = [sentences[i]]
            
    if current_chunk:
        chunks.append(Chunk(
            id=str(uuid.uuid4()),
            text=" ".join(current_chunk),
            source=source,
            strategy="semantic"
        ))
        
    return chunks

def chunk_document(text: str, source: str, strategy: Literal["fixed", "recursive", "semantic"] = "recursive") -> List[Chunk]:
    if strategy == "fixed":
        return fixed_size_chunking(text, source)
    elif strategy == "recursive":
        return recursive_structure_chunking(text, source)
    elif strategy == "semantic":
        return semantic_chunking(text, source)
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
