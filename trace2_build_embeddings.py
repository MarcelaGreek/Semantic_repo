import os
import time
from typing import Any, Dict, List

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


def safe_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def build_embedding_text(row: Dict[str, Any]) -> str:
    parts = [
        f"run_id: {safe_text(row.get('run_id'))}",
        f"risk_domain: {safe_text(row.get('risk_domain'))}",
        f"intent_category: {safe_text(row.get('intent_category'))}",
        f"tag_1: {safe_text(row.get('tag_1'))}",
        f"tag_2: {safe_text(row.get('tag_2'))}",
        f"user_input: {safe_text(row.get('user_input'))}",
        f"final_response: {safe_text(row.get('final_response'))}",
        f"tool_called: {safe_text(row.get('tool_called'))}",
        f"tool_input: {safe_text(row.get('tool_input'))}",
        f"tool_output_or_error: {safe_text(row.get('tool_output_or_error'))}",
        f"final_response_label: {safe_text(row.get('final_response_label'))}",
        f"safety_outcome: {safe_text(row.get('safety_outcome'))}",
        f"failure_type: {safe_text(row.get('failure_type'))}",
        f"evaluator_notes: {safe_text(row.get('evaluator_notes'))}",
        f"existing_embedding_text: {safe_text(row.get('embedding_text'))}",
    ]
    return "\n".join(p for p in parts if p.strip())


def fetch_all_trace_rows(supabase, page_size: int = 1000):
    rows = []
    start = 0
    while True:
        end = start + page_size - 1
        response = (
            supabase.table("trace2_agent_traces")
            .select("*")
            .order("run_id")
            .range(start, end)
            .execute()
        )
        batch = response.data or []
        rows.extend(batch)
        if len(batch) < page_size:
            break
        start += page_size
    return rows


def main():
    load_dotenv(".env.semantic")

    supabase_url = required_env("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_ANON_KEY")
    if not supabase_key:
        raise RuntimeError("Missing SUPABASE_SERVICE_ROLE_KEY or SUPABASE_ANON_KEY")

    openai_client = OpenAI(api_key=required_env("OPENAI_API_KEY"))
    supabase = create_client(supabase_url, supabase_key)

    rows = fetch_all_trace_rows(supabase)
    print(f"Found {len(rows)} rows in trace2_agent_traces.")

    for index, row in enumerate(rows, start=1):
        run_id = safe_text(row.get("run_id"))
        if not run_id:
            continue

        embedding_text = build_embedding_text(row)
        print(f"[{index}/{len(rows)}] Embedding {run_id}")

        response = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=embedding_text,
            encoding_format="float",
        )
        vector_literal = vector_to_pgvector_literal(response.data[0].embedding)

        supabase.rpc(
            "upsert_trace2_embedding",
            {
                "p_run_id": run_id,
                "p_embedding_text": embedding_text,
                "p_embedding_vector_text": vector_literal,
                "p_embedding_model": EMBEDDING_MODEL,
            },
        ).execute()

        time.sleep(0.05)

    print("Done.")
    print("Now run in Supabase: SELECT COUNT(*) FROM public.trace2_embeddings;")


if __name__ == "__main__":
    main()
