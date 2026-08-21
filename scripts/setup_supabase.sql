create extension if not exists vector;

create table if not exists rag_chunks (
  id uuid primary key default gen_random_uuid(),
  chunk_id text not null,
  content text not null,
  source text,
  strategy text,
  embedding vector(384)
);

-- We're using all-MiniLM-L6-v2 which outputs 384 dimensions
create index if not exists rag_chunks_embedding_idx
  on rag_chunks using ivfflat (embedding vector_cosine_ops) with (lists = 100);

-- Provide a function for similarity search
create or replace function match_documents (
  query_embedding vector(384),
  match_count int default 5
) returns table (
  chunk_id text,
  content text,
  source text,
  strategy text,
  similarity float
)
language sql
as $$
  select
    rag_chunks.chunk_id,
    rag_chunks.content,
    rag_chunks.source,
    rag_chunks.strategy,
    1 - (rag_chunks.embedding <=> query_embedding) as similarity
  from rag_chunks
  order by rag_chunks.embedding <=> query_embedding
  limit match_count;
$$;
