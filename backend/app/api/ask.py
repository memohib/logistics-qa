# app/api/ask.py

from aiohttp import request
from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from core.embeddings import load_embeddings,load_vector_store

from core.retriever import retrieve_chunks
from core.guardrails import GuardrailDecision
from core.confidence import ConfidenceScorer, compute_confidence
import os


router = APIRouter()

llm = ChatGroq(model="qwen/qwen3-32b", temperature=0.1, api_key=os.getenv("GROQ_REASON_API_KEY"))

class ChatMessage(BaseModel):
    role: str  
    content: str

class AskRequest(BaseModel):
    filename: str
    question: str
    top_k: int = 5
    chat_history: Optional[list[ChatMessage]] = []

def build_contextual_query(question: str, chat_history: list):

    if not chat_history:
        return question

    history_text = ""

    for msg in chat_history[-4:]:  # limit to last 4 turns
        history_text += f"{msg.role.upper()}: {msg.content}\n"

    contextual_query = f"""
Conversation so far:
{history_text}

Current question:
{question}

Rewritten standalone question:
"""

    return contextual_query


PROMPT= """Answer ONLY from the context below.
If answer not present, say: Not found in document."""


def  build_prompt(question: str, context: str, history_text: str) -> str:


    prompt = f"""
You are an expert document-grounded QA system. Your goal is to accurately answer the user's question using the provided CONTEXT.

Instructions:
1. Base your answer ONLY on the CONTEXT provided below.
2. If you are uncertain, explain WHAT you see in the context that is relevant, rather than saying 'Not found'.
3. Detail your reasoning before giving the final answer.

CONTEXT START
{context}
CONTEXT END

QUESTION:
{question}

Conversation history (for intent, not facts):
{history_text}

Return only the answering text. Do not include any other text
IF answer is not present in the context, return "Not found in document".
"""
    
    return prompt


@router.post("/ask")
def ask_question(request: AskRequest):
    import os
    file_base = os.path.splitext(request.filename)[0]
    # VECTOR_DB_PATH = f"./data/vector_db/{file_base}/faiss_index"
    vector_store = load_vector_store(source_filename=file_base)
    embeddings = load_embeddings()

    # try:
    #     vector_store = FAISS.load_local(
    #         VECTOR_DB_PATH,
    #         embeddings,
    #         allow_dangerous_deserialization=True
    #     )
    # except:
    #     raise HTTPException(status_code=400, detail="Vector store not found, please upload a document first")

    # Retrieve
    retrieval_results = retrieve_chunks(
        query=request.question,
        vector_store=vector_store,
        top_k=request.top_k,
        source_filename=file_base
    )
    print("retrieval_results",retrieval_results)

    guardrails = GuardrailDecision(verifier_llm=ChatGroq(model="openai/gpt-oss-120b", temperature=0, api_key=os.getenv("GROQ_REASON_API_KEY")), base_threshold=0.1)

    # Filter with dynamic threshold
    allowed_chunks = guardrails.filter_chunks(retrieval_results)
    
    if not allowed_chunks:
        return {
            "answer": "No relevant information found",
            "confidence": 0.1,
            "reason": "No chunks above similarity threshold",
            "sources": retrieval_results
        }
    
    # Generate answer ONLY from allowed chunks
    context = "\n\n".join(c["content"] for c in allowed_chunks)

    history_text = "\n".join(
        [f"{m.role}: {m.content}" for m in request.chat_history[-4:]]
    )
    answer = llm.invoke(build_prompt(request.question, context,history_text))
    answer_text = answer.content.strip()

    # If the model outputs reasoning tags (like Qwen or DeepSeek), remove them for the final answer
    import re
    answer_text = re.sub(r'<think>.*?</think>', '', answer_text, flags=re.DOTALL).strip()
    
    print("RAW LLM OUTPUT:", answer_text)

    if answer_text.lower() == "not found in document":    
        return {
            "answer": "Not found in document",
            "confidence": 0.1,
            "reason": "Model determined answer not present in filtered context",
            "sources": allowed_chunks
        }
        
    # LLM grounding verification
    validation = guardrails.verify(
        question=request.question,
        answer=answer_text,
        allowed_chunks=allowed_chunks
    )

    if not validation["allowed"]:
        return {
            "answer": "Not found in document",
            "confidence": 0.1,
            "reason": validation["reason"],
            "sources": allowed_chunks
        }

    # Compute confidence
    confidence = compute_confidence(
        allowed_chunks,
        verification_allowed=True
    )

    return {
        "answer": answer_text,
        "confidence": confidence,
        "sources": allowed_chunks
    }

if __name__ == "__main__":
    vector_store = load_vector_store(source_filename="LD53657-Carrier-RC")
    print(retrieve_chunks("What is the capital of France?", vector_store))