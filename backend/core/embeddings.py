from typing import List
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_huggingface.embeddings import HuggingFaceEndpointEmbeddings
from uuid import uuid4
from supabase import create_client
import os
from dotenv import load_dotenv

load_dotenv()

def load_embeddings():
    embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-mpnet-base-v2",task="feature-extraction",huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"))
    return embeddings

def get_supabase_client():
    return create_client(supabase_url=os.getenv("PROJECT_URL"), supabase_key=os.getenv("PUBLISHED_KEY"))

def create_supabase_embeddings(documents: List,source_filename: str):
    """
    Creates embeddings and stores them in Supabase.
    
    Args:
        documents: List of documents to embed
        source_filename: Name of the source file
    """
    embeddings = load_embeddings()
    client = get_supabase_client()
    for doc in documents:
        doc.metadata["source_document"] = source_filename
    
    vector_store = SupabaseVectorStore.from_documents(documents=documents, embedding=embeddings, client=client, table_name="documents",query_name="match_documents")
    return vector_store




def load_vector_store(source_filename: str):
    """Returns a vector store pre-filtered to the given source document."""
    embeddings = load_embeddings()
    client = get_supabase_client()
    return SupabaseVectorStore(
        client=client,
        embedding=embeddings,
        table_name="documents",
        query_name="match_documents",
    )
    
if __name__ == "__main__":
    print(get_supabase_client())