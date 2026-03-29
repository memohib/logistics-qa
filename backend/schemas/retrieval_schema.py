from pydantic import BaseModel
from typing import Dict, Any


class RetrievedChunk(BaseModel):
    chunk_id: int
    content: str
    metadata: Dict[str, Any]
    score: float
