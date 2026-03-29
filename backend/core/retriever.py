from schemas.retrieval_schema import RetrievedChunk
from core.embeddings import load_embeddings, get_supabase_client


def retrieve_chunks(query: str, vector_store, top_k: int = 5, source_filename: str = None):
    """Retrieve top-k chunks by calling match_documents RPC directly.

    Bypasses LangChain's SupabaseVectorStore search methods (which have
    version compatibility bugs with newer supabase-py) and calls the Supabase
    RPC directly, returning real cosine similarity scores.
    """
    # Embed the query using the same model used during upload
    embeddings = load_embeddings()
    query_vector = embeddings.embed_query(query)

    # Call the match_documents Postgres function directly
    client = get_supabase_client()
    response = client.rpc(
        "match_documents",
        {
            "query_embedding": query_vector,
            "filter": {"source_document": source_filename},
            "match_count": top_k,
        }
    ).execute()

    chunks = []
    for idx, row in enumerate(response.data):
        chunk = RetrievedChunk(
            chunk_id=idx,
            content=row["content"],
            metadata=row.get("metadata") or {},
            score=float(row["similarity"])
        )
        chunks.append(chunk.model_dump())

    # Sort highest similarity first
    chunks.sort(key=lambda x: x["score"], reverse=True)
    return chunks
