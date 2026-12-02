from backend.storage import get_connection


def init_rag_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS public.rag_documents (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_hash TEXT NOT NULL UNIQUE,
                file_size BIGINT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS public.rag_chunks (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                document_id UUID NOT NULL
                    REFERENCES public.rag_documents(id)
                    ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                page_number INTEGER,
                embedding vector(384) NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                UNIQUE (document_id, chunk_index)
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS rag_chunks_document_idx
            ON public.rag_chunks (document_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS rag_chunks_embedding_idx
            ON public.rag_chunks
            USING hnsw (embedding vector_cosine_ops)
        """)

        conn.commit()

    print("RAG database initialized successfully.")


if __name__ == "__main__":
    init_rag_db()
