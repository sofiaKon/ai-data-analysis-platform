from functools import lru_cache

import numpy as np
import re
from rank_bm25 import BM25Okapi

from backend.storage import get_connection


EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
EMBEDDING_DIMENSION = 384


@lru_cache(maxsize=1)
def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )


def generate_embeddings(texts: list[str]) -> np.ndarray:
    model = load_embedding_model()

    return model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )


def vector_to_string(vector) -> str:
    return "[" + ",".join(
        str(float(value)) for value in vector
    ) + "]"


def add_document(filename: str, file_bytes: bytes) -> dict:
    from backend.rag.document_loader import process_document
    processed = process_document(filename, file_bytes)

    with get_connection() as conn:
        existing = conn.execute("""
            SELECT id, filename, chunk_count
            FROM public.rag_documents
            WHERE file_hash = %s
        """, (processed["file_hash"],)).fetchone()

        if existing:
            return {
                "status": "duplicate",
                "document_id": str(existing["id"]),
                "filename": existing["filename"],
                "chunk_count": existing["chunk_count"]
            }

    chunks = processed["chunks"]

    embeddings = generate_embeddings(
        [chunk.page_content for chunk in chunks]
    )

    with get_connection() as conn:
        document = conn.execute("""
            INSERT INTO public.rag_documents (
                filename,
                file_type,
                file_hash,
                file_size,
                chunk_count
            )
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (file_hash) DO NOTHING
            RETURNING id
        """, (
            processed["filename"],
            processed["file_type"],
            processed["file_hash"],
            processed["file_size"],
            processed["chunk_count"]
        )).fetchone()

        if document is None:
            existing = conn.execute("""
                SELECT id, filename, chunk_count
                FROM public.rag_documents
                WHERE file_hash = %s
            """, (processed["file_hash"],)).fetchone()

            return {
                "status": "duplicate",
                "document_id": str(existing["id"]),
                "filename": existing["filename"],
                "chunk_count": existing["chunk_count"]
            }

        document_id = document["id"]

        with conn.cursor() as cur:
            cur.executemany("""
                INSERT INTO public.rag_chunks (
                    document_id,
                    chunk_index,
                    content,
                    page_number,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s::vector)
            """, [
                (
                    document_id,
                    chunk.metadata["chunk_index"],
                    chunk.page_content,
                    chunk.metadata.get("page_number"),
                    vector_to_string(embedding)
                )
                for chunk, embedding in zip(chunks, embeddings)
            ])

        conn.commit()

    return {
        "status": "success",
        "document_id": str(document_id),
        "filename": filename,
        "chunk_count": len(chunks),
        "character_count": processed["character_count"]
    }


def tokenize(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    tokens = list(words)
    for word in words:
        if re.search(r"[가-힣]", word):
            tokens.extend(word[i:i+2] for i in range(len(word)-1))
    return tokens


def search_documents(query: str, top_k: int = 5,
                     document_ids: list[str] | None = None,
                     min_similarity: float | None = None) -> list[dict]:
    if not query.strip():
        raise ValueError("Search query cannot be empty.")
    if not 1 <= top_k <= 50:
        raise ValueError("top_k must be between 1 and 50.")
    if document_ids == []:
        return []
    vector = vector_to_string(generate_embeddings([query])[0])
    sql = """
        SELECT c.id, c.document_id, d.filename, c.chunk_index,
               c.content, c.page_number,
               1 - (c.embedding <=> %s::vector) AS similarity
        FROM public.rag_chunks c
        JOIN public.rag_documents d ON c.document_id = d.id
    """
    params = [vector]
    if document_ids is not None:
        sql += " WHERE c.document_id = ANY(%s::uuid[])"
        params.append(document_ids)
    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    if not rows:
        return []
    corpus = [tokenize(row["content"]) for row in rows]
    query_tokens = tokenize(query)
    lexical = BM25Okapi(corpus).get_scores(query_tokens) if any(corpus) else np.zeros(len(rows))
    similarities = [float(row["similarity"]) for row in rows]
    vector_order = sorted(range(len(rows)), key=lambda i: similarities[i], reverse=True)
    lexical_order = sorted((i for i in range(len(rows)) if lexical[i] > 0),
                           key=lambda i: lexical[i], reverse=True)
    scores = {}
    for order, weight in ((vector_order[:max(30, top_k*3)], 1.0),
                          (lexical_order[:max(30, top_k*3)], 0.8)):
        for rank, i in enumerate(order, 1):
            scores[i] = scores.get(i, 0.0) + weight / (60 + rank)
    ranked = sorted(scores, key=lambda i: (scores[i], similarities[i]), reverse=True)
    results = []
    for i in ranked:
        if min_similarity is not None and similarities[i] < min_similarity:
            continue
        row = rows[i]
        results.append({"chunk_id": str(row["id"]), "document_id": str(row["document_id"]),
                        "filename": row["filename"], "chunk_index": row["chunk_index"],
                        "content": row["content"], "page_number": row["page_number"],
                        "similarity": similarities[i], "bm25_score": float(lexical[i]),
                        "hybrid_score": scores[i]})
        if len(results) == top_k:
            break
    return results


def get_documents() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT
                id,
                filename,
                file_type,
                file_size,
                chunk_count,
                created_at
            FROM public.rag_documents
            ORDER BY created_at DESC
        """).fetchall()

    return [
        {
            **row,
            "id": str(row["id"])
        }
        for row in rows
    ]


def delete_document(document_id: str) -> bool:
    with get_connection() as conn:
        result = conn.execute("""
            DELETE FROM public.rag_documents
            WHERE id = %s
        """, (document_id,))

        deleted = result.rowcount > 0
        conn.commit()

    return deleted


def get_statistics() -> dict:
    with get_connection() as conn:
        documents = conn.execute("""
            SELECT
                COUNT(*) AS total_documents,
                COALESCE(SUM(file_size), 0) AS total_bytes
            FROM public.rag_documents
        """).fetchone()

        chunks = conn.execute("""
            SELECT COUNT(*) AS total_chunks
            FROM public.rag_chunks
        """).fetchone()

    return {
        "total_documents": int(documents["total_documents"]),
        "total_chunks": int(chunks["total_chunks"]),
        "total_bytes": int(documents["total_bytes"]),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimension": EMBEDDING_DIMENSION
    }
