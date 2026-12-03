import logging
from uuid import UUID

from fastapi import APIRouter, File, UploadFile, HTTPException
from pydantic import BaseModel, Field

from backend.rag.vector_store import (
    add_document,
    get_documents,
    delete_document,
    get_statistics,
    search_documents
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/rag",
    tags=["RAG Document Q&A"]
)

MAX_FILE_SIZE = 20 * 1024 * 1024


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: list[UUID] | None = None
    min_similarity: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0
    )


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=5000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: list[UUID] | None = None


def normalize_ids(document_ids):
    if document_ids is None:
        return None

    return [str(document_id) for document_id in document_ids]


@router.post("/upload")
def upload_document(file: UploadFile = File(...)):
    try:
        content = file.file.read(MAX_FILE_SIZE + 1)

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Maximum file size is 20 MB."
            )

        return add_document(
            file.filename or "document.txt",
            content
        )

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        logger.exception("Document upload failed")

        raise HTTPException(
            status_code=500,
            detail="Document processing failed."
        ) from exc

    finally:
        file.file.close()


@router.get("/documents")
def list_documents():
    return get_documents()


@router.delete("/documents/{document_id}")
def remove_document(document_id: UUID):
    deleted = delete_document(str(document_id))

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    return {
        "status": "success",
        "document_id": str(document_id)
    }


@router.get("/statistics")
def statistics():
    return get_statistics()


@router.post("/search")
def semantic_search(request: SearchRequest):
    try:
        return search_documents(
            query=request.query,
            top_k=request.top_k,
            document_ids=normalize_ids(
                request.document_ids
            )
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        logger.exception("Semantic search failed")

        raise HTTPException(
            status_code=500,
            detail="Semantic search failed."
        ) from exc


@router.post("/ask")
def ask_document(request: QuestionRequest):
    try:
        from backend.rag.pipeline import answer_question
        return answer_question(
            question=request.question,
            top_k=request.top_k,
            document_ids=normalize_ids(
                request.document_ids
            ),
            min_similarity=request.min_similarity
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        logger.exception("RAG generation failed")

        raise HTTPException(
            status_code=502,
            detail="Answer generation failed."
        ) from exc
