import hashlib
import io
from pathlib import Path

from docx import Document as WordDocument
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def calculate_file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def load_document(filename: str, file_bytes: bytes) -> list[Document]:
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {extension}")

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    documents = []

    if extension == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))

        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()

            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page_number": page_number,
                            "file_type": "pdf"
                        }
                    )
                )

    elif extension == ".docx":
        doc = WordDocument(io.BytesIO(file_bytes))

        paragraphs = [
            paragraph.text
            for paragraph in doc.paragraphs
            if paragraph.text.strip()
        ]

        for table in doc.tables:
            for row in table.rows:
                paragraphs.append(
                    " | ".join(cell.text for cell in row.cells)
                )

        text = "\n".join(paragraphs).strip()

        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page_number": None,
                        "file_type": "docx"
                    }
                )
            )

    elif extension == ".txt":
        text = file_bytes.decode("utf-8-sig").strip()

        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page_number": None,
                        "file_type": "txt"
                    }
                )
            )

    if not documents:
        raise ValueError("No readable text was found in the document.")

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", ". ", " ", ""],
        length_function=len
    )

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index

    return chunks


def process_document(filename: str, file_bytes: bytes) -> dict:
    documents = load_document(filename, file_bytes)
    chunks = split_documents(documents)

    return {
        "filename": filename,
        "file_type": Path(filename).suffix.lower().lstrip("."),
        "file_hash": calculate_file_hash(file_bytes),
        "file_size": len(file_bytes),
        "character_count": sum(
            len(doc.page_content) for doc in documents
        ),
        "chunk_count": len(chunks),
        "chunks": chunks
    }
