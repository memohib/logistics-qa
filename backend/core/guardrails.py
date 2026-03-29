
import json
from typing import List, Dict, Any
from pydantic import BaseModel, ValidationError


# =========================
# Structured Output Schema
# =========================

class VerificationResult(BaseModel):
    supported: bool
    reason: str
    evidence_spans: List[str]


# =========================
# Guardrail Class
# =========================

class GuardrailDecision:

    def __init__(
        self,
        verifier_llm,
        base_threshold: float = 0.1,
        dynamic_factor: float = 0.75,
        max_chunks: int = 5
    ):
        """
        base_threshold: minimum acceptable similarity
        dynamic_factor: threshold = max_score * dynamic_factor
        max_chunks: number of retrieved chunks to consider
        """
        self.verifier_llm = verifier_llm
        self.base_threshold = base_threshold
        self.dynamic_factor = dynamic_factor
        self.max_chunks = max_chunks
    # -----------------------------------
    # Public Entry Point
    # -----------------------------------

    def filter_chunks(
        self,
        retrieval_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:

        if not retrieval_results:
            return []

        top_k = retrieval_results[:self.max_chunks]

        max_score = max(c["score"] for c in top_k)

        dynamic_threshold = max(
            self.base_threshold,
            max_score * self.dynamic_factor
        )

        allowed = [
            c for c in top_k
            if c["score"] >= dynamic_threshold
        ]

        return allowed
    

    # ================================
    # LLM Grounding Verification
    # ================================


    def verify(
        self,
        question: str,
        answer: str,
        allowed_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:

        if not allowed_chunks:
            return self._reject("No relevant chunks after filtering")

        context = "\n\n".join(
            f"[Chunk {i}] {c['content']}"
            for i, c in enumerate(allowed_chunks)
        )

        prompt = f"""
You are a strict document-grounding verifier.

Determine whether the ANSWER is fully supported
by the CONTEXT.

Rules:
- Use ONLY the provided context.
- Do NOT use external knowledge.
- If unsupported assumptions are required, mark supported=false.
- If logically derivable from context (like counting or aggregating items explicitly listed), mark supported=true.
- Be conservative.
- Return JSON only.

Return format:
{{
  "supported": true or false,
  "reason": "short explanation",
  "evidence_spans": ["exact short supporting text"]
}}

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
{answer}
"""

        try:
            response = self.verifier_llm.invoke(prompt)
            content = response.content.strip()
            if content.startswith("```"):
                content = content.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(content)
            result = VerificationResult(**parsed)

            if not result.supported:
                return self._reject(result.reason)

            return {
                "allowed": True,
                "reason": result.reason,
                "evidence_spans": result.evidence_spans
            }

        except (json.JSONDecodeError, ValidationError, Exception):
            return self._reject("Verifier output malformed")

    # ================================
    # Utility
    # ================================

    def _reject(self, reason: str):
        return {
            "allowed": False,
            "reason": reason,
            "evidence_spans": []
        }