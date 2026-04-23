"""
PDF document loader using PyMuPDF.
Extracts text from PDF files with page-level metadata.
"""

import fitz  # PyMuPDF
from pathlib import Path
from langchain_core.documents import Document


def load_pdf(file_path: str) -> list[Document]:
    """Load a PDF and return a list of Documents (one per page)."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    docs = []
    with fitz.open(str(path)) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                docs.append(Document(
                    page_content=text,
                    metadata={
                        "source": path.name,
                        "page": page_num,
                        "total_pages": len(pdf),
                    }
                ))
    return docs


def load_pdfs_from_directory(directory: str) -> list[Document]:
    """Load all PDFs from a directory."""
    dir_path = Path(directory)
    all_docs = []
    for pdf_file in sorted(dir_path.glob("*.pdf")):
        all_docs.extend(load_pdf(str(pdf_file)))
    return all_docs
