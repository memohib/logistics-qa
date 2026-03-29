"""
Quick local test to verify Supabase is connected and returning chunks.
Run from the backend/ directory:
    python test_retriever.py
"""
from dotenv import load_dotenv
load_dotenv()

from core.embeddings import load_embeddings, get_supabase_client

# ── 1. Test Supabase connection ────────────────────────────────────────────────
print("=" * 60)
print("TEST 1: Supabase connection")
try:
    client = get_supabase_client()
    print("  ✅ Connected to Supabase")
except Exception as e:
    print(f"  ❌ Connection failed: {e}")
    exit(1)

# ── 2. Check documents table has rows ─────────────────────────────────────────
print("=" * 60)
print("TEST 2: Documents table row count")
try:
    result = client.table("documents").select("id, metadata->>source_document", count="exact").execute()
    print(f"  ✅ Total rows in documents table: {result.count}")
    if result.count == 0:
        print("  ⚠️  Table is EMPTY — you need to upload a document first!")
    else:
        # Show unique source documents
        sources = set(r.get("source_document") for r in result.data)
        print(f"  📄 Source documents found: {sources}")
except Exception as e:
    print(f"  ❌ Table query failed: {e}")

# ── 3. Test match_documents RPC with a sample query ────────────────────────────
print("=" * 60)
SOURCE_FILENAME = "LD53657-Carrier-RC"   # ← change this to your uploaded filename
QUERY = "What is the document about?"

print(f"TEST 3: RPC match_documents for source='{SOURCE_FILENAME}'")
try:
    embeddings = load_embeddings()
    query_vector = embeddings.embed_query(QUERY)
    print(f"  ✅ Query embedded — vector dim: {len(query_vector)}")

    response = client.rpc(
        "match_documents",
        {
            "query_embedding": query_vector,
            "filter": {"source_document": SOURCE_FILENAME},
            "match_count": 3,
        }
    ).execute()

    print(f"  ✅ RPC returned {len(response.data)} chunks")
    for i, row in enumerate(response.data):
        print(f"\n  --- Chunk {i+1} ---")
        print(f"  Score    : {row.get('similarity', 'N/A'):.4f}")
        print(f"  Metadata : {row.get('metadata')}")
        print(f"  Content  : {row.get('content', '')[:200]}...")

except Exception as e:
    print(f"  ❌ RPC call failed: {e}")

print("=" * 60)
print("Done.")
