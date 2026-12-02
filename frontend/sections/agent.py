
import pandas as pd
import requests
import streamlit as st
from frontend.common import API_URL


def api_request(method, path, **kwargs):
    response = requests.request(
        method, f"{API_URL}{path}", timeout=30, **kwargs
    )
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"HTTP {response.status_code}: {detail}")
    return response.json()


def get_comments():
    result = api_request("GET", "/comments")
    return result if isinstance(result, list) else []


def metrics(comments):
    columns = st.columns(5)
    values = [
        ("Total", len(comments)),
        ("Pending", sum(c.get("status") == "pending" for c in comments)),
        ("Queued", sum(c.get("status") == "queued" for c in comments)),
        ("Processing", sum(c.get("status") == "processing" for c in comments)),
        ("Completed", sum(c.get("status") == "completed" for c in comments)),
    ]
    for col, (label, value) in zip(columns, values):
        col.metric(label, value)
    st.caption(
        f"Failed: {sum(c.get('status') == 'failed' for c in comments)}"
    )


def comment_table(comments, key, processed=False):
    if not comments:
        st.info("No comments found.")
        return

    df = pd.DataFrame(comments)
    columns = [
        name for name in [
            "platform",
            "author",
            "content",
            "status",
            "retry_count",
            "received_at",
        ]
        if name in df.columns
    ]

    st.dataframe(
        df[columns],
        use_container_width=True,
        hide_index=True,
        column_config={
            "platform": st.column_config.TextColumn("Platform", width="small"),
            "author": st.column_config.TextColumn("Author", width="medium"),
            "content": st.column_config.TextColumn("Comment", width="large"),
            "status": st.column_config.TextColumn("Status", width="small"),
            "retry_count": st.column_config.NumberColumn("Attempts", width="small"),
            "received_at": st.column_config.TextColumn("Received At"),
        },
    )

    options = [str(c["comment_id"]) for c in comments]
    labels = {
        str(c["comment_id"]): (
            f"{c.get('author', 'Unknown')} — "
            f"{str(c.get('content') or '')[:75]}"
        )
        for c in comments
    }

    selected = st.selectbox(
        "Select comment",
        options,
        format_func=lambda value: labels.get(value, value),
        key=f"{key}_selected",
    )

    comment = next(
        c for c in comments if str(c["comment_id"]) == selected
    )

    st.divider()
    st.subheader("Comment Details")
    st.write("**Author:**", comment.get("author", ""))
    st.write("**Platform:**", comment.get("platform", ""))
    st.write("**Comment ID:**", comment.get("comment_id", ""))
    st.write("**Comment:**")
    st.write(comment.get("content", ""))
    st.write("**Status:**", comment.get("status", ""))
    st.write("**Attempts:**", comment.get("retry_count", 0))

    if comment.get("error_message"):
        st.error(str(comment["error_message"]))

    st.write("**AI Reply:**")
    if comment.get("ai_reply"):
        st.success(comment["ai_reply"])
    else:
        st.info("Not generated yet.")

    if not processed:
        disabled = comment.get("status") in ("queued", "processing")
        if st.button(
            "Generate / Retry AI Reply",
            key=f"{key}_retry",
            disabled=disabled,
        ):
            try:
                result = api_request(
                    "POST",
                    f"/comments/{selected}/generate-reply",
                )
                st.success(result.get("message", "Reply queued"))
                st.rerun()
            except (requests.RequestException, RuntimeError) as exc:
                st.error(str(exc))


def comment_history():
    st.subheader("Comment History")

    if st.button("Refresh History"):
        st.rerun()

    try:
        comments = get_comments()
    except (requests.RequestException, RuntimeError) as exc:
        st.error(str(exc))
        return

    processed = [
        c for c in comments if c.get("status") == "completed"
    ]
    unprocessed = [
        c for c in comments if c.get("status") != "completed"
    ]

    unprocessed_tab, processed_tab = st.tabs([
        f"Unprocessed ({len(unprocessed)})",
        f"Processed ({len(processed)})",
    ])

    with unprocessed_tab:
        search = st.text_input(
            "Search comments",
            placeholder="Search by author or comment text...",
            key="agent_unprocessed_search",
        )

        status_filter = st.selectbox(
            "Filter by status",
            ["All", "pending", "queued", "processing", "failed"],
            key="agent_unprocessed_status",
        )

        filtered = unprocessed

        if status_filter != "All":
            filtered = [
                c for c in filtered
                if c.get("status") == status_filter
            ]

        if search.strip():
            query = search.strip().casefold()
            filtered = [
                c for c in filtered
                if query in str(c.get("author") or "").casefold()
                or query in str(c.get("content") or "").casefold()
            ]

        st.caption(f"Showing {len(filtered)} of {len(unprocessed)} comments")
        comment_table(filtered, "agent_unprocessed", processed=False)

    with processed_tab:
        search = st.text_input(
            "Search completed comments",
            placeholder="Search by author or comment text...",
            key="agent_processed_search",
        )

        filtered = processed

        if search.strip():
            query = search.strip().casefold()
            filtered = [
                c for c in filtered
                if query in str(c.get("author") or "").casefold()
                or query in str(c.get("content") or "").casefold()
                or query in str(c.get("ai_reply") or "").casefold()
            ]

        st.caption(f"Showing {len(filtered)} of {len(processed)} comments")
        comment_table(filtered, "agent_processed", processed=True)


def render():
    st.header("AI Agent — Automatic Comment Reply Service")

    try:
        health = api_request("GET", "/health")
        if health.get("worker_running"):
            st.success("FastAPI connected · Gemini worker running")
        else:
            st.warning("FastAPI connected · Gemini worker not running")
    except (requests.RequestException, RuntimeError) as exc:
        st.error(f"FastAPI backend unavailable: {exc}")
        return

    dashboard, history, settings = st.tabs([
        "Dashboard",
        "Comment History",
        "Settings",
    ])

    with dashboard:
        st.subheader("Comment Dashboard")

        if st.button("Refresh Dashboard"):
            st.rerun()

        try:
            comments = get_comments()
            metrics(comments)
        except (requests.RequestException, RuntimeError) as exc:
            st.error(f"Could not load comments: {exc}")

        st.subheader("Queue Pending Replies")

        limit_queue = st.number_input(
            "Maximum comments to queue",
            min_value=1,
            max_value=100,
            value=5,
            step=1,
        )

        if st.button("Queue Pending Replies"):
            try:
                result = api_request(
                    "POST",
                    "/comments/queue-pending",
                    json={"limit": int(limit_queue)},
                )
                st.success(f"Queued {result['queued']} comments")
                st.rerun()
            except (requests.RequestException, RuntimeError) as exc:
                st.error(str(exc))

        st.subheader("Import YouTube Comments")

        with st.form("youtube_import"):
            video = st.text_input("YouTube video URL or video ID")
            limit = st.number_input(
                "Maximum comments",
                min_value=1,
                max_value=100,
                value=20,
                step=1,
            )
            import_clicked = st.form_submit_button("Import Comments")

        if import_clicked:
            if not video.strip():
                st.warning("Enter a YouTube video URL or ID.")
            else:
                try:
                    result = api_request(
                        "POST",
                        "/youtube/import",
                        json={
                            "video": video.strip(),
                            "limit": int(limit),
                        },
                    )
                    st.success(
                        f"Imported: {result['imported']} | "
                        f"Duplicates: {result['duplicates']} | "
                        f"Fetched: {result['fetched']}"
                    )
                    st.rerun()
                except (requests.RequestException, RuntimeError) as exc:
                    st.error(f"YouTube import failed: {exc}")

        st.subheader("Test Gemini Reply")

        with st.form("ai_comment_form", clear_on_submit=True):
            content = st.text_area(
                "Comment",
                placeholder="Enter a test comment...",
            )
            submitted = st.form_submit_button("Generate AI Reply")

        if submitted:
            if not content.strip():
                st.warning("Please enter a comment.")
            else:
                try:
                    result = api_request(
                        "POST",
                        "/ask",
                        json={"content": content.strip()},
                    )
                    st.session_state["agent_last_comment_id"] = (
                        result["comment_id"]
                    )
                    st.success("Comment queued for generation.")
                except (requests.RequestException, RuntimeError) as exc:
                    st.error(str(exc))

        last_id = st.session_state.get("agent_last_comment_id")

        if last_id:
            st.subheader("Latest AI Response")

            try:
                item = api_request(
                    "GET",
                    f"/comments/{last_id}",
                )
                state = item.get("status")

                if state == "completed":
                    st.success(
                        item.get("ai_reply") or "Response completed"
                    )
                elif state == "failed":
                    st.error(
                        item.get("error_message") or "Generation failed"
                    )
                else:
                    st.info(f"Current status: {state}")

                    if st.button("Refresh Response"):
                        st.rerun()

            except (requests.RequestException, RuntimeError) as exc:
                st.error(str(exc))

    with history:
        comment_history()

    with settings:
        st.subheader("Service Settings")
        st.text_input(
            "FastAPI Server",
            value=API_URL,
            disabled=True,
        )
        st.info(
            "Replies are stored in Supabase. "
            "They are not published to YouTube."
        )
