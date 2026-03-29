from unstructured.partition.pdf import partition_pdf
from collections import defaultdict
import hashlib
import re

from unstructured.documents.elements import Title, Table
from bs4 import BeautifulSoup

from schemas.table_schema import TableSummary, TABLE_SUMMARY_SCHEMA

import json


def generate_structured_table_summary(llm, table_text, table_html):

    prompt = f"""
        You are analyzing a logistics document table.

        Below is:
        1. Extracted table text
        2. Raw HTML representation

        Your task:
        Analyze the table and return a structured JSON summary.

        {TABLE_SUMMARY_SCHEMA}

        Table Text:
        {table_text}

        Table HTML:
        {table_html}
"""
    llm_with_strcutured_response = llm.with_structured_output(TableSummary)
    response = llm_with_strcutured_response.invoke(prompt)

    try:
        summary_json = response.dict()
        print("Generated structured summary:", summary_json)


    except Exception:
        summary_json = {
            "table_type": "unknown",
            "entities_detected": [],
            "key_values": {},
            "numeric_fields": [],
            "row_count": 0,
            "confidence": 0.0
        }

    return summary_json


def html_table_to_markdown(html_table):
    soup = BeautifulSoup(html_table, "html.parser")
    table = soup.find("table")

    if not table:
        return ""

    rows = table.find_all("tr")
    markdown = ""

    for i, row in enumerate(rows):
        cells = row.find_all(["td", "th"])
        cell_texts = [cell.get_text(strip=True) for cell in cells]

        markdown += "| " + " | ".join(cell_texts) + " |\n"

        # Add header separator after first row
        if i == 0:
            markdown += "| " + " | ".join(["---"] * len(cell_texts)) + " |\n"

    return markdown

def generate_table_summary(llm, table_text, table_html):

    prompt = f"""
You are analyzing a logistics document table.

Below is:
1. Extracted table text
2. Raw HTML representation

Explain clearly what this table represents.
Identify:
- What entity it describes
- What type of data it contains
- What business purpose it serves

Keep summary concise (2-4 sentences).

Table Text:
{table_text}

Table HTML:
{table_html}
"""

    response = llm.invoke(prompt)

    return response.content.strip()


def parse_html_table_structure(html_table:str):
    """
    Converts HTML table into structured row blocks.

    Returns:
        List[Dict] → each dict represents one row
    """
    soup = BeautifulSoup(html_table, "html.parser")
    table = soup.find("table")

    if not table:
        return []

    headers = []
    header_row = table.find("thead")

    if header_row:
        headers = [
            th.get_text(strip=True) for th in header_row.find_all("th")
        ]

    rows = []

    body = table.find("tbody")
    if not body:
        return []

    for tr in body.find_all("tr"):
        cells = tr.find_all(["td", "th"])

        cell_values = [cell.get_text(strip=True) for cell in cells]

        row_dict = {}

        # Map with headers if possible
        if headers and len(headers) == len(cell_values):
            for h, v in zip(headers, cell_values):
                row_dict[h] = v
        else:
            # Fallback if headers mismatch
            for idx, val in enumerate(cell_values):
                row_dict[f"col_{idx}"] = val

        rows.append(row_dict)

    return rows

def rows_to_semantic_blocks(rows):
    """
    Converts structured rows into clean semantic blocks.
    """

    blocks = []

    for row in rows:
        block_lines = []

        for key, value in row.items():
            if value and value.strip():
                block_lines.append(f"{key}: {value}")

        if block_lines:
            blocks.append("\n".join(block_lines))

    return blocks

def detect_repeated_blocks(text):
    """
    Groups similar lines together using hashing.
    Detects repeating structural units without regex bias.
    """

    lines = [line.strip() for line in text.split("\n") if line.strip()]

    pattern_map = defaultdict(list)

    for line in lines:
        # Normalize numbers to placeholder to detect structural similarity
        normalized = re.sub(r"\d+", "<NUM>", line)

        key = hashlib.md5(normalized.encode()).hexdigest()
        pattern_map[key].append(line)

    # Keep only patterns that repeat
    repeated = [group for group in pattern_map.values() if len(group) > 1]

    return repeated

def html_table_to_text(html_table):
    soup = BeautifulSoup(html_table, "html.parser")
    rows = soup.find_all("tr")

    clean_rows = []

    for row in rows:
        cells = [cell.get_text(strip=True) for cell in row.find_all(["td", "th"])]
        if not cells:
            continue

        row_text = " | ".join(cells)
        clean_rows.append(row_text)

    return "\n".join(clean_rows)
 

def document_to_elements(file_path):
    elements = partition_pdf(
        filename = file_path,
        infer_table_structure=True,
        strategy="hi_res"
    )
    return elements


def group_by_sections(elements):


    sections = []
    current_section = {"title": "Unknown", "content": {"text": "", "tables": []}}

    for el in elements:

        if isinstance(el, Title):
            # Save previous section
            if current_section["content"]["text"] or current_section["content"]["tables"]:
                sections.append(current_section)

            current_section = {
                "title": str(el),
                "content": {"text": "", "tables": []}   
            }

        else:
            if isinstance(el, Table):
                current_section["content"]["tables"].append(el)
            else:
                current_section["content"]["text"] += str(el.text) + "\n"

    if current_section["content"]["text"] or current_section["content"]["tables"]:
        sections.append(current_section)

    return sections


def normalize_sections(sections, llm):

    normalized = []

    for sec in sections:

        pages = set()
        text = sec["content"]["text"].strip()
        content_parts = []

        if text:
            content_parts.append(text)

        for table in sec["content"]["tables"]:

            html = getattr(table.metadata, "text_as_html", "")
            table_text = getattr(table, "text", "")

            if not html:
                continue

            # Structured LLM call
            summary_json = generate_structured_table_summary(
                llm,
                table_text,
                html
            )

            markdown_table = html_table_to_markdown(html)

            table_block = (
                "\n--- TABLE STRUCTURED SUMMARY ---\n"
                + json.dumps(summary_json, indent=2)
                + "\n\n--- TABLE DATA ---\n"
                + markdown_table
            )

            content_parts.append(table_block)

            if getattr(table.metadata, "page_number", None):
                pages.add(table.metadata.page_number)

        combined_text = "\n\n".join(content_parts).strip()

        normalized.append({
            "title": sec["title"],
            "text": combined_text,
            "pages": list(pages)
        })

    return normalized



def parse_document(file_path, llm):
    elements = document_to_elements(file_path)
    sections = group_by_sections(elements)
    normalized_sections = normalize_sections(sections, llm)
    return normalized_sections