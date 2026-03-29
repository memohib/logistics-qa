import os
from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from langchain_groq import ChatGroq
from core.document_parsing import parse_document
from core.document_chunk import create_documents
from core.embeddings import create_supabase_embeddings,load_embeddings
from dotenv import load_dotenv


from pathlib import Path
try:
    from dotenv import load_dotenv, set_key
except Exception:
    load_dotenv = None
    set_key = None

router = APIRouter()
load_dotenv()  # Load environment variables from .env file
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1, api_key=os.getenv("GROQ_REASON_API_KEY"))
UPLOAD_DIR = "./data/uploads"

@router.post("/upload")
async def upload_document(file: UploadFile = File(...), session_id: str = Form(None)):
    
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")
    
    file_name = os.path.splitext(file.filename)[0]

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as f:
        f.write(await file.read())
    try:
        # Process the document
        sections = parse_document(file_path,llm)

        # Create Langchain documents for embedding
        documents = create_documents(sections)

        # Inject session_id into metadata to track which session "owns" these chunks
        if session_id:
            for doc in documents:
                doc.metadata["session_id"] = session_id

        if not documents:
            raise HTTPException(status_code=400, detail="No content extracted")
        
        # Create embeddings and store in FAISS
        embeddings = load_embeddings()
        
        # if os.path.exists(os.path.join(VECTOR_DB_PATH, f"{file_name}_index.faiss")):
        #     vector_store = FAISS.load_local(VECTOR_DB_PATH, embeddings, allow_dangerous_deserialization=True)
        # else:        
        vector_store = create_supabase_embeddings(documents, source_filename=file_name)
        
        # vector_store.save_local(VECTOR_DB_PATH, allow_dangerous_serialization=True)

        return {
            "message": "Document uploaded and indexed successfully",
            "num_sections": len(sections),
            "num_chunks": len(documents)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        # Clean up the file so we don't store PDFs permanently
        if os.path.exists(file_path):
            os.remove(file_path)