# app/api/extract.py

from fastapi import APIRouter, HTTPException
from langchain_groq import ChatGroq
from core.embeddings import load_embeddings, get_supabase_client
from schemas.shipment_schema import ShipmentSchema
from core.deterministic_parser import clean_currency, clean_weight
import json
from pydantic import BaseModel
import os

class ExtractRequest(BaseModel):
    filename: str

router = APIRouter()


@router.post("/extract")
def extract_structured_data(request: ExtractRequest):
    file_base = os.path.splitext(request.filename)[0]

    embeddings = load_embeddings()

    try:
        # Embed the extraction query and call Supabase RPC directly
        query_vector = embeddings.embed_query("shipment details")
        client = get_supabase_client()
        response = client.rpc(
            "match_documents",
            {
                "query_embedding": query_vector,
                "filter": {"source_document": file_base},
                "match_count": 20,
            }
        ).execute()

        full_context = "\n\n".join([row["content"] for row in response.data])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to retrieve chunks: {str(e)}")

    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.1, api_key=os.getenv("GROQ_REASON_API_KEY"))

    prompt = f"""
    You are a document-grounded evidence extractor.

    Your job is ONLY to extract exact supporting text spans from the context.
    Do NOT infer or summarize.
    Do NOT structure the data.
    Do NOT guess missing fields.

    If a field does not appear explicitly, return null.

    Return JSON ONLY in this format:

    {{
    "shipment_id": string or null,
    "shipper": string or null,
    "consignee": string or null,
    "pickup_datetime": string or null,
    "delivery_datetime": string or null,
    "equipment_type": string or null,
    "mode": string or null,
    "rate": string or null,
    "currency": string or null,
    "weight": string or null,
    "carrier_name": string or null
    }}

    Each value must be an exact substring from the context.

    CONTEXT START
    {full_context}
    CONTEXT END

    JSON:
    """



    response = llm.invoke(prompt)

    try:
        evidence = json.loads(response.content)
        # structured_data = json.loads(response.content)
    except:
        return {"error": "Invalid JSON from LLM"}
    
    # Deterministic Cleaning
    rate, currency = clean_currency(evidence.get("rate"))
    weight = clean_weight(evidence.get("weight"))

    final_data = ShipmentSchema(
        shipment_id=evidence.get("shipment_id"),
        shipper=evidence.get("shipper"),
        consignee=evidence.get("consignee"),
        pickup_datetime=evidence.get("pickup_datetime"),
        delivery_datetime=evidence.get("delivery_datetime"),
        equipment_type=evidence.get("equipment_type"),
        mode=evidence.get("mode"),
        rate=rate,
        currency=currency or evidence.get("currency"),
        weight=weight,
        carrier_name=evidence.get("carrier_name"),
    )

    return final_data.model_dump()

    
 