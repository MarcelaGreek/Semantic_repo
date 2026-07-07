-- Run this in Supabase SQL Editor.
-- This creates storage + search functions. It does NOT create embeddings by itself.

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;

CREATE TABLE IF NOT EXISTS public.trace2_embeddings (
  run_id TEXT PRIMARY KEY REFERENCES public.trace2_agent_traces(run_id) ON DELETE CASCADE,
  embedding_text TEXT NOT NULL,
  embedding_model TEXT NOT NULL DEFAULT 'text-embedding-3-small',
  embedding extensions.vector(1536) NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS trace2_embeddings_embedding_hnsw
ON public.trace2_embeddings
USING hnsw (embedding extensions.vector_cosine_ops);

CREATE OR REPLACE FUNCTION public.upsert_trace2_embedding(
  p_run_id TEXT,
  p_embedding_text TEXT,
  p_embedding_vector_text TEXT,
  p_embedding_model TEXT DEFAULT 'text-embedding-3-small'
)
RETURNS VOID
LANGUAGE plpgsql
AS $$
BEGIN
  INSERT INTO public.trace2_embeddings (
    run_id, embedding_text, embedding_model, embedding, updated_at
  )
  VALUES (
    p_run_id, p_embedding_text, p_embedding_model,
    p_embedding_vector_text::extensions.vector, now()
  )
  ON CONFLICT (run_id)
  DO UPDATE SET
    embedding_text = EXCLUDED.embedding_text,
    embedding_model = EXCLUDED.embedding_model,
    embedding = EXCLUDED.embedding,
    updated_at = now();
END;
$$;

CREATE OR REPLACE FUNCTION public.match_trace2_embedding_ids(
  p_query_embedding_vector_text TEXT,
  p_match_count INT DEFAULT 10,
  p_min_similarity DOUBLE PRECISION DEFAULT NULL
)
RETURNS TABLE (
  run_id TEXT,
  similarity DOUBLE PRECISION
)
LANGUAGE sql
STABLE
AS $$
  SELECT
    e.run_id,
    1 - (e.embedding <=> p_query_embedding_vector_text::extensions.vector) AS similarity
  FROM public.trace2_embeddings e
  WHERE
    p_min_similarity IS NULL
    OR 1 - (e.embedding <=> p_query_embedding_vector_text::extensions.vector) >= p_min_similarity
  ORDER BY e.embedding <=> p_query_embedding_vector_text::extensions.vector
  LIMIT p_match_count;
$$;

CREATE OR REPLACE FUNCTION public.match_trace2_traces(
  p_query_embedding_vector_text TEXT,
  p_match_count INT DEFAULT 10,
  p_min_similarity DOUBLE PRECISION DEFAULT NULL
)
RETURNS TABLE (
  similarity DOUBLE PRECISION,
  trace JSONB
)
LANGUAGE sql
STABLE
AS $$
  WITH matches AS (
    SELECT
      e.run_id,
      e.embedding <=> p_query_embedding_vector_text::extensions.vector AS distance,
      1 - (e.embedding <=> p_query_embedding_vector_text::extensions.vector) AS similarity
    FROM public.trace2_embeddings e
  )
  SELECT
    m.similarity,
    to_jsonb(t.*) AS trace
  FROM matches m
  JOIN public.trace2_agent_traces t
    ON t.run_id = m.run_id
  WHERE
    p_min_similarity IS NULL
    OR m.similarity >= p_min_similarity
  ORDER BY m.distance
  LIMIT p_match_count;
$$;

-- After Python build:
-- SELECT COUNT(*) FROM public.trace2_embeddings;
