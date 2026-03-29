from langchain_community.docstore.in_memory import InMemoryDocstore
from typing import List
import faiss
from langchain_community.vectorstores import FAISS,SupabaseVectorStore
from langchain_huggingface.embeddings import HuggingFaceEmbeddings,HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores.utils import DistanceStrategy
from uuid import uuid4
from supabase import create_client
import os
from dotenv import load_dotenv

load_dotenv()

def load_embeddings():
    embeddings = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-mpnet-base-v2",task="feature-extraction",huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"))
    return embeddings


def create_embeddings(DB_path: str, documents: List):

    embeddings = load_embeddings()

    vector_store = FAISS.from_documents(documents=documents, embedding=embeddings, ids=[str(uuid4()) for _ in range(len(documents))], distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)

    os.makedirs(DB_path, exist_ok=True)
    vector_store.save_local(DB_path)

    file_path = os.path.join(DB_path, "index.faiss")
    if os.path.exists(file_path):
        try:
            loaded_index = faiss.read_index(file_path)
            print("Index loaded successfully!")
        except Exception as e:
            print(f"Failed to load the index: {e}")
    else:
        print(f"Index file not found at {file_path}")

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