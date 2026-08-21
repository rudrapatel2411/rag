from supabase import create_client, Client
from app.config import settings
from app.schemas import Chunk
from app.embeddings import embed_texts, embed_query
from typing import List, Tuple

supabase: Client = create_client(settings.supabase_url, settings.supabase_service_key)

def insert_chunks(chunks: List[Chunk]):
    if not chunks:
        return
        
    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)
    
    records = []
    for chunk, emb in zip(chunks, embeddings):
        records.append({
            "chunk_id": chunk.id,
            "content": chunk.text,
            "source": chunk.source,
            "strategy": chunk.strategy,
            "embedding": emb
        })
        
    # Insert in batches if it's too large, but for now a direct insert is fine
    response = supabase.table("rag_chunks").insert(records).execute()
    return response

def similarity_search(query: str, k: int = 5) -> List[Tuple[Chunk, float]]:
    query_emb = embed_query(query)
    
    # We call the RPC function `match_documents` we created in setup_supabase.sql
    response = supabase.rpc(
        "match_documents",
        {
            "query_embedding": query_emb,
            "match_count": k
        }
    ).execute()
    
    results = []
    for row in response.data:
        chunk = Chunk(
            id=row["chunk_id"],
            text=row["content"],
            source=row["source"],
            strategy=row["strategy"]
        )
        similarity = row["similarity"]
        results.append((chunk, similarity))
        
    return results
