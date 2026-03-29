from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from core.embeddings import get_supabase_client

router = APIRouter()

class CleanupRequest(BaseModel):
    session_id: str

@router.post("/cleanup")
async def cleanup_session(request: CleanupRequest):
    """
    Deletes all vector chunks from the database that match the provided session_id.
    """
    try:
        client = get_supabase_client()
        # the Supabase delete method executes a DELETE WHERE metadata->>'session_id' = request.session_id
        response = client.table("documents").delete().eq("metadata->>session_id", request.session_id).execute()
        
        return {"message": "Successfully cleared session data from Supabase."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear session data: {str(e)}")
