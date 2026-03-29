# app/core/confidence.py

from typing import List, Dict
import re


class ConfidenceScorer:

    def __init__(
        self,
        similarity_weight: float = 0.7,
        agreement_weight: float = 0.2,
        coverage_weight: float = 0.1
    ):
        self.similarity_weight = similarity_weight
        self.agreement_weight = agreement_weight
        self.coverage_weight = coverage_weight

    # ---------------------------------------------------
    # Similarity Component
    # ---------------------------------------------------
    def similarity_score(self, retrieval_results: List[Dict]) -> float:
        if not retrieval_results:
            return 0.0
        return retrieval_results[0]["score"]

    # ---------------------------------------------------
    #  Chunk Agreement Score
    # ---------------------------------------------------
    def agreement_score(self, answer: str, retrieval_results: List[Dict]) -> float:
        """
        Measures how many retrieved chunks support the answer.
        """

        if not retrieval_results:
            return 0.0

        answer_tokens = set(re.findall(r"\w+", answer.lower()))

        supporting_chunks = 0

        for chunk in retrieval_results:
            chunk_text = chunk.get("content") or chunk.get("text", "")
            chunk_tokens = set(re.findall(r"\w+", chunk_text.lower()))
            overlap = answer_tokens.intersection(chunk_tokens)

            if len(overlap) / max(len(answer_tokens), 1) > 0.4:
                supporting_chunks += 1

        return supporting_chunks / len(retrieval_results)

    # ---------------------------------------------------
    #  Coverage Score
    # ---------------------------------------------------
    def coverage_score(self, answer: str, retrieval_results: List[Dict]) -> float:
        """
        Measures percentage of answer tokens covered in top chunk.
        """

        if not retrieval_results:
            return 0.0

        answer_tokens = set(re.findall(r"\w+", answer.lower()))
        top_chunk = retrieval_results[0].get("content") or retrieval_results[0].get("text", "")
        
        matches = sum(1 for token in answer_tokens if token in top_chunk)
        
        if len(answer_tokens) == 0:
            return 0.0

       

        return matches / len(answer_tokens)

    # ---------------------------------------------------
    #  Final Confidence Score
    # ---------------------------------------------------
    def compute(
        self,
        answer: str,
        retrieval_results: List[Dict]
    ) -> float:

        sim = self.similarity_score(retrieval_results)
        agree = self.agreement_score(answer, retrieval_results)
        cover = self.coverage_score(answer, retrieval_results)

        confidence = (
            sim * self.similarity_weight
            + agree * self.agreement_weight
            + cover * self.coverage_weight
        )

        return round(min(confidence, 1.0), 3)

def compute_confidence(
    allowed_chunks: List[Dict],
    verification_allowed: bool
) -> float:

    if not verification_allowed:
        return 0.1

    if not allowed_chunks:
        return 0.1

    avg_similarity = (
        sum(c["score"] for c in allowed_chunks) /
        len(allowed_chunks)
    )

    # pgvector cosine similarities often hover around 0.1 to 0.5 for valid semantic matches.
    # We normalize this so that a similarity of ~0.4 represents peak semantic reliance.
    normalized_sim = min(avg_similarity / 0.4, 1.0)
    
    # If the LLM verification passed, we are fundamentally highly confident.
    # Base confidence is 0.7. The remaining 0.29 relies on the strength of the text overlap.
    confidence = 0.7 + (0.29 * normalized_sim)

    # Clamp range
    confidence = max(0.1, min(confidence, 0.99))

    return round(confidence, 3)