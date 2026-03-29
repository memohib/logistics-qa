from langchain_community.docstore.document import Document


def create_documents(sections):

    documents = []

    for sec in sections:

        page_content = sec.get("text", "").strip()

        if not page_content:
            continue

        documents.append(
            Document(
                page_content=page_content,
                metadata={
                    "title": sec["title"],
                    "pages": sec["pages"]
                }
            )
        )

    return documents
