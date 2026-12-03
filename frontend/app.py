
import sys
import importlib
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

start_service = importlib.import_module(
    "frontend.backend_manager"
).start_service


st.set_page_config(
    page_title="AI & Data Analysis Platform",
    page_icon="🤖",
    layout="wide"
)

st.title("AI & Data Analysis Platform")
st.caption("Term Project · FastAPI + Streamlit")


PAGES = {
    "AI Agent": "agent",
    "Titanic": "titanic",
    "MNIST": "mnist",
    "CNN Classification": "cnn",
    "YOLO Detection": "yolo",
    "RAG Document Q&A": "rag",
}


@st.cache_data(ttl=20, show_spinner=False)
def backend_health():
    return start_service()


def render_module(module_name):
    module = importlib.import_module(
        f"frontend.sections.{module_name}"
    )
    module.render()


pages = [
    st.Page(
        lambda name=name: render_module(name),
        title=title,
        url_path=name
    )
    for title, name in PAGES.items()
]

page = st.navigation(pages)


try:
    if page.url_path not in ("agent", "titanic", ""):
        st.sidebar.caption("Independent workspace")
    else:
        with st.sidebar:
            with st.spinner("Connecting to backend..."):
                backend_health()

            st.success("Backend Online")

except (RuntimeError, OSError) as exc:
    st.sidebar.error("Backend Offline")
    st.sidebar.caption(str(exc))

    if st.sidebar.button("Reconnect Backend"):
        backend_health.clear()
        st.rerun()


page.run()
