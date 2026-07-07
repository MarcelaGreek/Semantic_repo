"""
trace2_build_embeddings_v2.py

Improved Trace2 embedding builder.

Main change from the previous version:
- If trace2_agent_traces.embedding_text already exists, this script uses it directly.
- If embedding_text is empty, it builds a fallback text from the row columns.

Important:
- This script reads from Supabase table: public.trace2_agent_traces
- This script writes to Supabase table: public.trace2_embeddings
- It does NOT read from a local CSV file.
- It does NOT modify the original trace2_agent_traces rows.
"""

import os
import time
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client


EMBEDDING_MODEL = "text-embedding-3-small"


def required_env(name: str) -> str:
    """
    Read a required environment variable.
    Stop with a clear error if it is missing.
    """
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def vector_to_pgvector_literal(vector: List[float]) -> str:
    """
    Convert OpenAI vector list into pgvector string format.

    OpenAI gives:
        [0.0123, -0.0456, 0.0789]

    Supabase pgvector RPC receives:
        "[0.0123,-0.0456,0.0789]"
    """
    return "[" + ",".join(f"{x:.10f}" for x in vector) + "]"


def safe_text(value: Any) -> str:
    """
    Convert any value into clean text.
    """
    if value is None:
        return ""
    return str(value).strip()


def build_embedding_text(row: Dict[str, Any]) -> str:
    """
    Build the text used to create the embedding for ONE row.

    Preferred behavior:
    1. Use the existing trace2_agent_traces.embedding_text column.
       Your CSV/table already has this clean semantic text.
    2. If that column is empty, build a fallback from other columns.

    This avoids unnecessary duplication and uses your curated embedding_text.
    """

    # Best case: use the existing curated embedding_text column.
    existing_embedding_text = safe_text(row.get("embedding_text"))
    if existing_embedding_text:
        return existing_embedding_text

    # Fallback: build a readable text block from row columns.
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
    ]

    return "\n".join(part for part in parts if part.strip())


def fetch_all_trace_rows(supabase, page_size: int = 1000) -> List[Dict[str, Any]]:
    """
    Fetch all rows from trace2_agent_traces.

    The current toy dataset has 80 rows, but this pagination works for larger tables too.
    """
    rows: List[Dict[str, Any]] = []
    start = 0

    while True:
        end = start + page_size - 1

        response = (
            supabase
            .table("trace2_agent_traces")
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


def count_existing_embeddings(supabase) -> int:
    """
    Count rows already stored in trace2_embeddings.
    This is only for progress/debugging.
    """
    response = (
        supabase
        .table("trace2_embeddings")
        .select("run_id", count="exact")
        .limit(1)
        .execute()
    )
    return response.count or 0


def main() -> None:
    """
    Main flow:

    1. Load .env.semantic.
    2. Connect to Supabase.
    3. Connect to OpenAI.
    4. Read all trace rows.
    5. For each trace row:
    - use existing embedding_text if available - create OpenAI embedding vector
    - save/upsert into trace2_embeddings
    """

    load_dotenv(".env.semantic")

    supabase_url = required_env("SUPABASE_URL")

    # Use service_role only if you intentionally placed it in .env.semantic.
    # Otherwise use anon/publishable key.
    #
    # For your preference, use:
    # SUPABASE_ANON_KEY=...
    supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_ANON_KEY")
    if not supabase_key:
        raise RuntimeError("Missing SUPABASE_SERVICE_ROLE_KEY or SUPABASE_ANON_KEY")

    openai_api_key = required_env("OPENAI_API_KEY")

    supabase = create_client(supabase_url, supabase_key)
    openai_client = OpenAI(api_key=openai_api_key)

    rows = fetch_all_trace_rows(supabase)
    print(f"Found {len(rows)} rows in trace2_agent_traces.")

    if not rows:
        print("No rows found. Check SUPABASE_URL, key, and table name.")
        return

    try:
        existing_count = count_existing_embeddings(supabase)
        print(f"Existing rows in trace2_embeddings before build: {existing_count}")
    except Exception as error:
        print("Could not count trace2_embeddings.")
        print("Make sure you ran trace2_embeddings_setup.sql first.")
        raise error

    for index, row in enumerate(rows, start=1):
        run_id = safe_text(row.get("run_id"))
        if not run_id:
            print(f"[{index}/{len(rows)}] Skipping row without run_id.")
            continue

        embedding_text = build_embedding_text(row)

        if not embedding_text:
            print(f"[{index}/{len(rows)}] Skipping {run_id}: empty embedding text.")
            continue

        used_existing = bool(safe_text(row.get("embedding_text")))
        source_label = "existing embedding_text column" if used_existing else "fallback built text"

        print(f"[{index}/{len(rows)}] Embedding {run_id} using {source_label}.")

        embedding_response = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=embedding_text,
            encoding_format="float",
        )

        vector = embedding_response.data[0].embedding
        vector_literal = vector_to_pgvector_literal(vector)

        # Calls the Supabase SQL function created by trace2_embeddings_setup.sql.
        # It inserts a new embedding row or updates the existing one for the same run_id.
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

    final_count = count_existing_embeddings(supabase)
    print("Done.")
    print(f"Rows in trace2_embeddings after build: {final_count}")
    print("Supabase check:")
    print("SELECT COUNT(*) FROM public.trace2_embeddings;")


if __name__ == "__main__":
    main()
