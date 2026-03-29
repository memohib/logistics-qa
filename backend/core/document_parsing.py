import json
import pdfplumber
from schemas.table_schema import TableSummary, TABLE_SUMMARY_SCHEMA


def generate_structured_table_summary(llm, table_markdown):
    """
    Uses the LLM to analyze the markdown table extracted by pdfplumber and returns a JSON summary.
    """
    prompt = f"""
        You are analyzing a logistics document table.

        Below is the extracted table data in Markdown format.
        
        Your task:
        Analyze the table and return a structured JSON summary mapping its key contents and meaning.

        {TABLE_SUMMARY_SCHEMA}

        Table Markdown Data:
        {table_markdown}
    """
    try:
        llm_with_structured_response = llm.with_structured_output(TableSummary)
        response = llm_with_structured_response.invoke(prompt)
        summary_json = response.dict()
        print("Generated structured summary successfully.")
    except Exception as e:
        print(f"Error generating summary: {e}")
        summary_json = {
            "table_type": "unknown",
            "entities_detected": [],
            "key_values": {},
            "numeric_fields": [],
            "row_count": 0,
            "confidence": 0.0
        }

    return summary_json


def list_to_markdown_table(table_matrix):
    """
    Converts a standard 2D array (list of lists) into a GitHub-flavored Markdown table.
    """
    if not table_matrix or len(table_matrix) == 0:
        return ""

    markdown = ""
    for i, row in enumerate(table_matrix):
        # Clean nulls/None to empty strings and remove interior line breaks
        clean_row = [str(cell).replace('\n', ' ').strip() if cell else "" for cell in row]
        markdown += "| " + " | ".join(clean_row) + " |\n"

        # Add header separator after first row
        if i == 0:
            markdown += "| " + " | ".join(["---"] * len(clean_row)) + " |\n"

    return markdown


def extract_text_outside_tables(page):
    """
    Extracts only the text that is NOT inside any table bounding box.
    This prevents duplicate content where table text appears both in
    the raw text extraction and in the structured table extraction.
    """
    # Get table bounding boxes
    table_bboxes = [table.bbox for table in page.find_tables()]

    if not table_bboxes:
        # No tables on this page — return all text
        return page.extract_text() or ""

    # Crop OUT the table regions and extract only the remaining text
    # We do this by filtering words that fall inside table bounding boxes
    words = page.extract_words()
    non_table_words = []

    for word in words:
        inside_table = False
        for bbox in table_bboxes:
            # bbox = (x0, top, x1, bottom)
            if (word["x0"] >= bbox[0] and word["x1"] <= bbox[2] and
                    word["top"] >= bbox[1] and word["bottom"] <= bbox[3]):
                inside_table = True
                break
        if not inside_table:
            non_table_words.append(word)

    if not non_table_words:
        return ""

    # Reconstruct text from words, grouping by line (similar y-position)
    lines = []
    current_line = [non_table_words[0]]

    for word in non_table_words[1:]:
        # If the word is on a new line (y position differs by more than 3 points)
        if abs(word["top"] - current_line[-1]["top"]) > 3:
            lines.append(" ".join(w["text"] for w in current_line))
            current_line = [word]
        else:
            current_line.append(word)

    if current_line:
        lines.append(" ".join(w["text"] for w in current_line))

    return "\n".join(lines)


def detect_title_from_text(text):
    """
    Heuristic title detection: looks for the first short, bold-looking line
    (typically all-caps or short phrases at the top of a page section).
    Falls back to 'Unknown' if nothing stands out.
    """
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    if not lines:
        return "Unknown"

    first_line = lines[0]

    # Heuristic: if the first line is short (< 80 chars) and looks like a heading,
    # use it as the section title
    if len(first_line) < 80:
        return first_line

    return "Unknown"


def parse_document(file_path, llm):
    """
    Main entrypoint: parses PDF using the lightweight pdfplumber library.
    Extracts text (excluding table regions to avoid duplication) alongside
    fully structured tables. Groups output by page, with heuristic title detection.
    Returns a list of standardized dicts compatible with create_documents().
    """
    normalized_sections = []

    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            page_num = i + 1
            content_parts = []

            # Extract ONLY text outside of table bounding boxes (prevents duplication)
            text = extract_text_outside_tables(page)
            if text and text.strip():
                content_parts.append(text.strip())

            # Extract fully-formatted tables
            tables = page.extract_tables()
            if tables:
                for table in tables:
                    markdown_table = list_to_markdown_table(table)

                    if not markdown_table.strip():
                        continue

                    summary_json = generate_structured_table_summary(llm, markdown_table)

                    table_block = (
                        "\n--- TABLE STRUCTURED SUMMARY ---\n"
                        + json.dumps(summary_json, indent=2)
                        + "\n\n--- TABLE DATA ---\n"
                        + markdown_table
                    )

                    content_parts.append(table_block)

            # Form final layout for this section/page
            combined_text = "\n\n".join(content_parts).strip()

            if combined_text:
                # Attempt to detect a meaningful title from the page text
                title = detect_title_from_text(text) if text else f"Page {page_num}"

                normalized_sections.append({
                    "title": title,
                    "text": combined_text,
                    "pages": [page_num]
                })

    return normalized_sections