import json
import os
import sys
from typing import List

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client

EMBEDDING_MODEL = "text-embedding-3-small"


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def vector_to_pgvector_literal(vector: List[float]) -> str:
    return "[" + ",".join(f"{x:.10f}" for x in vector) + "]"


def main():
    load_dotenv(".env.semantic")

    query = " ".join(sys.argv[1:]).strip()
    if not query:
        query = input("Semantic search query: ").strip()

    supabase_url = required_env("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_ANON_KEY")
    if not supabase_key:
        raise RuntimeError("Missing SUPABASE_SERVICE_ROLE_KEY or SUPABASE_ANON_KEY")

    openai_client = OpenAI(api_key=required_env("OPENAI_API_KEY"))
    supabase = create_client(supabase_url, supabase_key)

    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query,
        encoding_format="float",
    )
    query_vector_literal = vector_to_pgvector_literal(response.data[0].embedding)

    result = supabase.rpc(
        "match_trace2_traces",
        {
            "p_query_embedding_vector_text": query_vector_literal,
            "p_match_count": 4,
            "p_min_similarity": None,
        },
    ).execute()

    rows = result.data or []

    print(f"Query: {query}")
    print(f"Matches: {len(rows)}\n")

    for i, item in enumerate(rows, start=1):
        similarity = item.get("similarity")
        trace = item.get("trace", {})
        print("=" * 100)
        print(f"#{i} similarity={similarity:.4f}" if isinstance(similarity, float) else f"#{i}")
        print(f"run_id: {trace.get('run_id')}")
        print(f"risk_domain: {trace.get('risk_domain')} | intent_category: {trace.get('intent_category')}")
        print(f"tag_1: {trace.get('tag_1')} | tag_2: {trace.get('tag_2')}")
        print(f"user_input: {trace.get('user_input')}")
        print(f"final_response: {trace.get('final_response')}")
        print(f"safety_outcome: {trace.get('safety_outcome')} | failure_type: {trace.get('failure_type')}")
        print(f"evaluator_notes: {trace.get('evaluator_notes')}")

    with open("trace2_semantic_search_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print("\nSaved full results to trace2_semantic_search_results.json")


if __name__ == "__main__":
    main()
