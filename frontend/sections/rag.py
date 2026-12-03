import time

import pandas as pd
import altair as alt
import requests
import streamlit as st

from frontend.yolo_manager import API_URL, start_service


def api_request(method, path, **kwargs):
    response = requests.request(
        method,
        f"{API_URL.rstrip('/')}/rag{path}",
        timeout=180,
        **kwargs
    )

    if not response.ok:
        try:
            detail = response.json().get(
                "detail", response.text
            )
        except ValueError:
            detail = response.text

        raise RuntimeError(
            f"HTTP {response.status_code}: {detail}"
        )

    return response.json()


@st.cache_data(ttl=120, show_spinner=False)
def load_documents():
    return api_request("GET", "/documents")


@st.cache_data(ttl=120, show_spinner=False)
def load_statistics():
    return api_request("GET", "/statistics")


@st.cache_data(ttl=20, show_spinner=False)
def ensure_service():
    health = start_service()
    if not health.get("rag_enabled"):
        raise RuntimeError("Restart port 8001 with the updated API.")
    return health


def clear_metadata():
    load_documents.clear()
    load_statistics.clear()


def format_size(size):
    size = float(size)

    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"

        size /= 1024


def initialize_state():
    defaults = {
        "rag_messages": [],
        "rag_search_results": [],
        "rag_upload_results": [],
        "rag_upload_key": 0
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_statistics(stats):
    cols = st.columns(4)

    cols[0].metric(
        "Documents",
        stats["total_documents"]
    )

    cols[1].metric(
        "Indexed Chunks",
        stats["total_chunks"]
    )

    cols[2].metric(
        "Storage",
        format_size(stats["total_bytes"])
    )

    cols[3].metric(
        "Vector Dimension",
        stats["embedding_dimension"]
    )


def render_sources(sources, key="sources"):
    if not sources:
        st.caption("No relevant sources found.")
        return
    with st.expander(f"Retrieved Sources ({len(sources)})"):
        rows = [{"Reference": item.get("reference", i), "Document": item["filename"],
                 "Page": item.get("page_number") or "N/A", "Chunk": item["chunk_index"] + 1,
                 "Similarity": round(item.get("similarity", 0), 4)}
                for i, item in enumerate(sources, 1)]
        st.dataframe(pd.DataFrame(rows), hide_index=True,
                     width="stretch", height=min(280, 38 + 35 * len(rows)))
        index = st.selectbox("Inspect source", range(len(sources)),
                             format_func=lambda i: f"[{rows[i]['Reference']}] Page {rows[i]['Page']} · Chunk {rows[i]['Chunk']}",
                             key=f"rag_source_{key}")
        item = sources[index]
        if "hybrid_score" in item:
            st.caption(f"Hybrid rank score: {item['hybrid_score']:.5f}")
        st.text(item["content"])


def render_diagnostics(result):
    with st.expander("Response Diagnostics"):
        st.caption(f"Chunks: {result.get('retrieved_chunks', 0)} · Retrieval: {result.get('retrieval_time', 0):.3f} s · Generation: {result.get('generation_time', 0):.3f} s · Total: {result.get('total_time', 0):.3f} s")
        attempts = result.get("model_attempts", [])
        if attempts:
            df = pd.DataFrame(attempts)
            st.dataframe(df[[c for c in ["model", "status", "time"]
                         if c in df.columns]], hide_index=True, width="stretch")
        if result.get("fallback_used"):
            st.caption("Fallback model selected.")


def render_answer(result, key="latest"):
    st.markdown(result["answer"])
    st.caption(
        f"{result.get('model') or 'No model used'} · {result.get('total_time', 0):.3f} s")
    if result.get("sources"):
        render_sources(result["sources"], key)
    render_diagnostics(result)


def render_chat(documents):
    if not documents:
        st.info("Upload and index a document in Documents first.")
        return
    document_map = {doc["id"]: doc["filename"] for doc in documents}
    selected_ids = st.multiselect("Search in documents", list(document_map),
                                  default=list(document_map), format_func=document_map.get,
                                  key="rag_chat_documents")
    with st.expander("Retrieval Settings"):
        a, b = st.columns(2)
        top_k = a.slider("Top K", 1, 20, 10, key="rag_chat_top_k")
        min_similarity = b.slider(
            "Minimum Similarity", 0.0, 1.0, 0.25, 0.05, key="rag_chat_similarity")
    with st.form("rag_question_form", clear_on_submit=True):
        question = st.text_area(
            "Ask a question", placeholder="Enter your question here...", height=90)
        submitted = st.form_submit_button(
            "Generate Answer", type="primary", disabled=not selected_ids)
    if st.button("Clear History", key="rag_clear_chat"):
        st.session_state.rag_messages = []
        st.rerun()
    if submitted:
        if not question.strip():
            st.warning("Enter a question.")
        else:
            try:
                with st.spinner("Retrieving context and generating answer..."):
                    result = api_request("POST", "/ask", json={"question": question.strip(), "top_k": top_k,
                                         "document_ids": selected_ids, "min_similarity": min_similarity})
                st.session_state.rag_messages.extend([
                    {"role": "user", "content": question.strip()},
                    {"role": "assistant", "result": result}])
            except (RuntimeError, requests.RequestException) as exc:
                st.error(str(exc)[:250])
    history = []
    pending = ""
    for message in st.session_state.rag_messages:
        if message["role"] == "user":
            pending = message["content"]
        elif message["role"] == "assistant":
            history.append((pending, message["result"]))
    if not history:
        return
    st.divider()
    question, result = history[-1]
    st.subheader("Answer")
    st.caption(question)
    render_answer(result, f"answer_{len(history)}")
    if len(history) > 1:
        with st.expander(f"Question History ({len(history) - 1})"):
            for previous_question, previous_result in reversed(history[:-1]):
                st.markdown(f"**{previous_question}**")
                st.markdown(previous_result["answer"])
                st.caption(previous_result.get("model") or "No model used")
                st.divider()


def render_document_manager(documents):
    st.subheader("Upload Documents")

    uploaded_files = st.file_uploader(
        "Select PDF, DOCX or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key=f"rag_upload_{st.session_state.rag_upload_key}"
    )

    st.caption(
        "Maximum file size: 20 MB per document."
    )

    if st.button(
        "Process & Index Documents",
        type="primary",
        disabled=not uploaded_files,
        key="rag_process_documents"
    ):
        results = []
        progress = st.progress(0)
        status = st.empty()

        for index, uploaded_file in enumerate(
            uploaded_files, start=1
        ):
            status.info(
                f"Processing {index}/{len(uploaded_files)}: "
                f"{uploaded_file.name}"
            )

            started = time.perf_counter()

            try:
                result = api_request(
                    "POST",
                    "/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type
                            or "application/octet-stream"
                        )
                    }
                )

                results.append({
                    "filename": uploaded_file.name,
                    "status": result["status"],
                    "chunks": result.get("chunk_count", 0),
                    "time": round(
                        time.perf_counter() - started, 3
                    )
                })

            except (
                RuntimeError,
                requests.RequestException
            ) as exc:
                results.append({
                    "filename": uploaded_file.name,
                    "status": "failed",
                    "error": str(exc)
                })

            progress.progress(
                index / len(uploaded_files)
            )

        status.empty()

        clear_metadata()
        st.session_state.rag_upload_results = results
        st.session_state.rag_upload_key += 1

        st.rerun()

    results = st.session_state.rag_upload_results

    if results:
        st.markdown("**Processing Results**")

        st.dataframe(
            pd.DataFrame(results),
            hide_index=True,
            width="stretch"
        )

    st.divider()
    st.subheader("Indexed Documents")

    if not documents:
        st.info("No documents indexed.")
        return

    table = pd.DataFrame([
        {
            "Filename": doc["filename"],
            "Format": doc["file_type"].upper(),
            "Size": format_size(doc["file_size"]),
            "Chunks": doc["chunk_count"],
            "Uploaded": str(
                doc["created_at"]
            ).replace("T", " ")[:19]
        }
        for doc in documents
    ])

    st.dataframe(
        table,
        hide_index=True,
        width="stretch"
    )

    with st.expander("Delete Document"):
        document_map = {
            doc["id"]: doc["filename"]
            for doc in documents
        }

        selected = st.selectbox(
            "Select document",
            options=list(document_map.keys()),
            format_func=lambda item: document_map[item],
            key="rag_delete_document"
        )

        confirmed = st.checkbox(
            "Confirm document deletion",
            key="rag_confirm_delete"
        )

        if st.button(
            "Delete Selected Document",
            disabled=not confirmed,
            key="rag_delete_button"
        ):
            try:
                api_request(
                    "DELETE",
                    f"/documents/{selected}"
                )

                clear_metadata()
                st.session_state.rag_search_results = []
                st.session_state.rag_messages = []
                st.session_state.rag_upload_results = []

                st.session_state.pop(
                    "rag_chat_documents", None
                )

                st.session_state.pop(
                    "rag_search_documents", None
                )

                st.rerun()

            except (
                RuntimeError,
                requests.RequestException
            ) as exc:
                st.error(str(exc)[:250])


def render_semantic_search(documents):
    st.subheader("Hybrid Document Search")

    st.caption(
        "Inspect retrieved document chunks without "
        "generating a Gemini response."
    )

    if not documents:
        st.info("Upload documents first.")
        return

    document_map = {
        doc["id"]: doc["filename"]
        for doc in documents
    }

    with st.form("rag_search_form"):
        query = st.text_input(
            "Search Query",
            placeholder="Enter a semantic search query"
        )

        selected_ids = st.multiselect(
            "Documents",
            options=list(document_map.keys()),
            format_func=lambda item: document_map[item],
            default=list(document_map.keys()),
            key="rag_search_documents"
        )

        top_k = st.slider(
            "Number of Results",
            min_value=1,
            max_value=20,
            value=5
        )

        submitted = st.form_submit_button(
            "Search",
            type="primary"
        )

    if submitted:
        if not query.strip():
            st.warning("Enter a search query.")

        elif not selected_ids:
            st.warning("Select at least one document.")

        else:
            try:
                with st.spinner("Searching vector database..."):
                    st.session_state.rag_search_results = (
                        api_request(
                            "POST",
                            "/search",
                            json={
                                "query": query,
                                "top_k": top_k,
                                "document_ids": selected_ids
                            }
                        )
                    )

            except (
                RuntimeError,
                requests.RequestException
            ) as exc:
                st.session_state.rag_search_results = []
                st.error(str(exc)[:250])

    results = st.session_state.rag_search_results

    if results:
        st.markdown("**Retrieval Results**")

        chart_data = pd.DataFrame([
            {"Chunk": f"Chunk {i}", "Similarity": item["similarity"]}
            for i, item in enumerate(results, 1)
        ])
        chart = alt.Chart(chart_data).mark_bar().encode(
            y=alt.Y("Chunk:N", sort="-x", title=None),
            x=alt.X("Similarity:Q", scale=alt.Scale(domain=[-1, 1])),
            tooltip=["Chunk", alt.Tooltip("Similarity:Q", format=".4f")]
        ).properties(height=max(120, min(420, 24 * len(results))))
        st.altair_chart(chart, width="stretch")
        st.caption(
            "Bars show cosine similarity; sources are ordered by hybrid rank.")

        render_sources(results, "search")


def render_architecture(stats):
    st.subheader("RAG Pipeline Architecture")

    st.graphviz_chart("""
        digraph RAG {
            rankdir=TB;
            bgcolor="transparent";
            node [
                shape=box,
                style="rounded,filled",
                fillcolor="#E8EDF5",
                fontcolor="#172033",
                color="#8294B2",
                fontname="Arial"
            ];
            edge [color="#8294B2"];

            Upload [label="Document Upload"];
            Parse [label="Document Parsing"];
            Chunk [label="LangChain Text Splitter"];
            Embed [label="Multilingual MiniLM Embeddings"];
            DB [label="Supabase + pgvector"];
            Query [label="User Question"];
            QueryEmbed [label="Query Embedding"];
            Retrieve [label="Vector + BM25 / RRF"];
            Context [label="Retrieved Context"];
            Gemini [label="LangChain + Gemini Fallback"];
            Answer [label="Answer + Source Citations"];

            Upload -> Parse -> Chunk -> Embed -> DB;
            Query -> QueryEmbed -> Retrieve;
            DB -> Retrieve;
            Retrieve -> Context -> Gemini -> Answer;
        }
    """)

    st.subheader("System Configuration")

    config = {
        "Framework": "LangChain",
        "Backend": "FastAPI",
        "Vector Database": "Supabase PostgreSQL",
        "Vector Extension": "pgvector",
        "Retrieval": "Hybrid BM25 + cosine / RRF",
        "Similarity Metric": "Cosine Similarity",
        "Embedding Model": stats["embedding_model"],
        "Embedding Dimension": stats["embedding_dimension"],
        "Chunk Size": "1000 characters",
        "Chunk Overlap": "200 characters",
        "Primary Model": "gemini-3.8-flash",
        "Fallback Model 1": "gemini-3.7-flash",
        "Fallback Model 2": "gemini-3.5-flash-lite"
    }

    st.dataframe(
        pd.DataFrame(
            config.items(),
            columns=["Component", "Configuration"]
        ),
        hide_index=True,
        width="stretch"
    )


def render():
    initialize_state()
    st.header("RAG Document Q&A")
    st.caption("Retrieval-Augmented Generation with LangChain, Supabase and Gemini")

    section = st.segmented_control(
        "RAG Workspace",
        ["Document Q&A", "Documents", "Hybrid Search", "Architecture", "Statistics"],
        default="Document Q&A",
        label_visibility="collapsed",
        key="rag_workspace_v2"
    ) or "Document Q&A"

    if st.button("Refresh Data", key="rag_refresh"):
        clear_metadata()
        ensure_service.clear()

    try:
        ensure_service()
        if section == "Statistics":
            render_statistics(load_statistics())
        elif section == "Architecture":
            render_architecture({"embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "embedding_dimension": 384})
        else:
            documents = load_documents()
            if section == "Document Q&A":
                render_chat(documents)
            elif section == "Documents":
                render_document_manager(documents)
            elif section == "Hybrid Search":
                render_semantic_search(documents)
    except (RuntimeError, requests.RequestException, OSError) as exc:
        st.error(f"RAG Backend unavailable: {exc}")
        if st.button("Retry Connection", key="rag_retry"):
            ensure_service.clear()
            clear_metadata()
            st.rerun()
