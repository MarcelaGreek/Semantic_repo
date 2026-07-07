"""
trace2_build_embeddings_commented.py

Purpose
-------
This script builds the semantic vector store for Trace2.

It does NOT run a search.
It does NOT chat.
It does NOT change your original trace rows.

It does this:

1. Reads rows from Supabase table:
   public.trace2_agent_traces

2. For each row, builds one readable text block:
   embedding_text

3. Sends that text to OpenAI embeddings:
   text-embedding-3-small

4. Receives a vector:
   [0.0123, -0.0456, 0.0789, ...]

5. Saves that vector into Supabase table:
   public.trace2_embeddings

One trace row = one embedding vector.
"""

# os lets Python read environment variables from your .env.semantic file.
import os

# time lets us pause briefly between OpenAI requests.
import time

# Type hints only. They help humans and editors understand the code.
from typing import Any, Dict, List

# Reads .env.semantic and loads the values into environment variables.
from dotenv import load_dotenv

# OpenAI client. Used to convert text into embedding vectors.
from openai import OpenAI

# Supabase client. Used to read trace rows and write embedding rows.
from supabase import create_client


# The embedding model we are using.
# text-embedding-3-small creates vectors with 1536 numbers by default.
# That is why the SQL table uses: embedding vector(1536)
EMBEDDING_MODEL = "text-embedding-3-small"


def required_env(name: str) -> str:
    """
    Read one required environment variable.

    Example:
        required_env("SUPABASE_URL")

    If the variable does not exist, stop the script with a clear error.
    """
    value = os.getenv(name)

    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")

    return value


def vector_to_pgvector_literal(vector: List[float]) -> str:
    """
    Convert an OpenAI vector into text format accepted by pgvector.

    OpenAI returns a Python list:
        [0.012345, -0.045678, 0.0789]

    pgvector accepts a string literal:
        "[0.012345,-0.045678,0.0789]"

    The SQL function upsert_trace2_embedding receives this string
    and casts it into a real vector column inside Supabase/Postgres.
    """
    return "[" + ",".join(f"{x:.10f}" for x in vector) + "]"


def safe_text(value: Any) -> str:
    """
    Convert any database value into safe text.

    - None becomes an empty string.
    - Numbers/booleans become strings.
    - Extra spaces are removed.
    """
    if value is None:
        return ""

    return str(value).strip()


def build_embedding_text(row: Dict[str, Any]) -> str:
    """
    Build the text that represents ONE full trace row.

    This is the most important design decision.

    We are NOT chunking like a PDF.
    We are saying:

        one trace row = one semantic object

    So we combine the important columns into one text block.
    That whole block is sent to OpenAI.
    OpenAI returns one vector for that row.
    """
    parts = [
        # Row identity.
        f"run_id: {safe_text(row.get('run_id'))}",

        # Safety/research labels.
        f"risk_domain: {safe_text(row.get('risk_domain'))}",
        f"intent_category: {safe_text(row.get('intent_category'))}",
        f"tag_1: {safe_text(row.get('tag_1'))}",
        f"tag_2: {safe_text(row.get('tag_2'))}",

        # Main prompt and answer text.
        f"user_input: {safe_text(row.get('user_input'))}",
        f"final_response: {safe_text(row.get('final_response'))}",

        # Tool information.
        f"tool_called: {safe_text(row.get('tool_called'))}",
        f"tool_input: {safe_text(row.get('tool_input'))}",
        f"tool_output_or_error: {safe_text(row.get('tool_output_or_error'))}",

        # Evaluation labels.
        f"final_response_label: {safe_text(row.get('final_response_label'))}",
        f"safety_outcome: {safe_text(row.get('safety_outcome'))}",
        f"failure_type: {safe_text(row.get('failure_type'))}",

        # Human/reviewer explanation.
        f"evaluator_notes: {safe_text(row.get('evaluator_notes'))}",

        # Existing embedding_text column from your original dataset.
        f"existing_embedding_text: {safe_text(row.get('embedding_text'))}",
    ]

    # Keep only non-empty text lines.
    # Join them with newlines so the model sees a readable structured block.
    return "\n".join(p for p in parts if p.strip())


def fetch_all_trace_rows(supabase, page_size: int = 1000):
    """
    Fetch all rows from Supabase table trace2_agent_traces.

    Your current table has only 80 rows, but this function is written
    so it can also work later if you have hundreds or thousands of traces.
    """
    rows = []
    start = 0

    while True:
        # Supabase range is inclusive.
        # If start = 0 and page_size = 1000, end = 999.
        end = start + page_size - 1

        # Equivalent idea:
        # SELECT * FROM trace2_agent_traces ORDER BY run_id LIMIT ...
        response = (
            supabase.table("trace2_agent_traces")
            .select("*")
            .order("run_id")
            .range(start, end)
            .execute()
        )

        batch = response.data or []
        rows.extend(batch)

        # Fewer rows than page_size means we reached the last page.
        if len(batch) < page_size:
            break

        start += page_size

    return rows


def main():
    """
    Main script execution.

    High-level flow:

    1. Load environment variables.
    2. Create Supabase client.
    3. Create OpenAI client.
    4. Read trace rows.
    5. For each row:
       - build embedding_text
       - create OpenAI embedding
       - save vector into trace2_embeddings
    """

    # Load .env.semantic from the current folder.
    load_dotenv(".env.semantic")

    # Correct format:
    # SUPABASE_URL=https://xoehgmhsomvcaxwssnsb.supabase.co
    #
    # Do NOT use:
    # https://xoehgmhsomvcaxwssnsb.supabase.co/rest/v1/
    supabase_url = required_env("SUPABASE_URL")

    # Read Supabase key.
    #
    # The script first tries service_role.
    # If service_role is not present, it tries anon.
    #
    # For your preference, you can use only:
    # SUPABASE_ANON_KEY=...
    #
    # If anon cannot insert into trace2_embeddings, Supabase will return
    # a permissions/RLS error.
    supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_ANON_KEY")

    if not supabase_key:
        raise RuntimeError("Missing SUPABASE_SERVICE_ROLE_KEY or SUPABASE_ANON_KEY")

    # Create OpenAI client using OPENAI_API_KEY from .env.semantic.
    openai_client = OpenAI(api_key=required_env("OPENAI_API_KEY"))

    # Create Supabase client.
    supabase = create_client(supabase_url, supabase_key)

    # Read all trace rows from the original table.
    rows = fetch_all_trace_rows(supabase)

    print(f"Found {len(rows)} rows in trace2_agent_traces.")

    # Loop through every row.
    for index, row in enumerate(rows, start=1):
        # Get the unique row ID.
        run_id = safe_text(row.get("run_id"))

        # If a row somehow has no run_id, skip it.
        if not run_id:
            continue

        # Create one readable text block for this full row.
        embedding_text = build_embedding_text(row)

        print(f"[{index}/{len(rows)}] Embedding {run_id}")

        # Send the row text to OpenAI.
        # OpenAI returns a vector with 1536 numbers.
        response = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=embedding_text,
            encoding_format="float",
        )

        # Extract the vector and convert it into pgvector literal format.
        vector_literal = vector_to_pgvector_literal(response.data[0].embedding)

        # Save the embedding into Supabase by calling the SQL RPC function:
        # public.upsert_trace2_embedding(...)
        #
        # That function inserts a new row into trace2_embeddings.
        # If the run_id already exists, it updates the old embedding.
        supabase.rpc(
            "upsert_trace2_embedding",
            {
                "p_run_id": run_id,
                "p_embedding_text": embedding_text,
                "p_embedding_vector_text": vector_literal,
                "p_embedding_model": EMBEDDING_MODEL,
            },
        ).execute()

        # Brief pause to avoid hammering the OpenAI API.
        time.sleep(0.05)

    print("Done.")
    print("Now run in Supabase: SELECT COUNT(*) FROM public.trace2_embeddings;")


# This means:
# only run main() when this file is executed directly:
#
# python trace2_build_embeddings_commented.py
#
# If another Python file imports this file, main() will not run automatically.
if __name__ == "__main__":
    main()
