from pydantic import BaseModel


class TableSummary(BaseModel):
    table_type: str
    entities_detected: list[str]
    key_values: dict
    numeric_fields: list[dict]
    row_count: int
    confidence: float

TABLE_SUMMARY_SCHEMA = """
Return JSON ONLY with this structure:

{
  "table_type": "short descriptive name",
  "entities_detected": [string],
  "key_values": {string: string},
  "numeric_fields": [
    {"field": string, "value": string}
  ],
  "row_count": integer,
  "confidence": float (0.0 - 1.0)
}

Rules:
- Extract only information explicitly present in table.
- Do NOT infer missing values.
- Do NOT hallucinate fields.
- If uncertain, leave field empty or null.
- Must return valid JSON only.
"""
