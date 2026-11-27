"""Convert database rows into LangChain documents and citation metadata."""

from langchain_core.documents import Document

from app.schemas.agent import Source


SOURCE_FIELDS = ("source_id", "report_id", "title", "category_code", "revision")


def to_document(row: dict) -> Document:
    return Document(
        page_content=row["content"],
        metadata={
            "source_id": f"RPT-{row['report_id']}",
            "report_id": row["report_id"],
            "title": row["title"],
            "category_code": row["category_code"],
            "revision": row["revision"],
            "overview": row["overview"],
            "distance": row["distance"],
        },
    )


def source_of(document: Document) -> dict:
    return Source.model_validate(
        {field: document.metadata[field] for field in SOURCE_FIELDS}
    ).model_dump()
