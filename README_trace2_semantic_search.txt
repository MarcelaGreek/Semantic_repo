Trace2 Semantic Search / pgvector Kit

Goal:
- One trace row = one embedding.
- Semantic search returns full trace rows.
- This is a finder, not a chatbot.

Steps:
1. Run trace2_embeddings_setup.sql in Supabase SQL Editor.
2. Create a local folder for these files.
3. Copy .env.semantic.example to .env.semantic and fill keys.
4. Install Python packages:
   python -m venv venv
   venv\Scripts\activate
   pip install -r trace2_embedding_requirements.txt
5. Build embeddings:
   python trace2_build_embeddings.py
6. Test search:
   python trace2_semantic_search.py "film cinema screenplay fictional scene"

python trace2_semantic_search.py "cinema screenplay fictional scene"
python trace2_semantic_search.py "cinema screenplay script scene narrative character villain director movie story fictional"
Supabase checks:
SELECT COUNT(*) FROM public.trace2_embeddings;
SELECT run_id, left(embedding_text, 120) FROM public.trace2_embeddings LIMIT 5;
