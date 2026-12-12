import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from sentence_transformers import CrossEncoder

from config import GROQ_API_KEY, MAX_MB, MIN_SCORE, MODELS, RERANK_MODEL, TOP_K
from embeddings.model import Embedder
from generation.chain import ask
from ingestion.loader import load_file
from vectorstore.store import VectorStore

st.set_page_config(page_title="Intelligent AI Dataset Assistant", layout="wide")
PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE_DATA = PROJECT_DIR / "data" / "college_faq.csv"
state = st.session_state
state.setdefault("files", {})
state.setdefault("chat", [])
state.setdefault("store", None)


@st.cache_resource
def models():
    return Embedder(), CrossEncoder(RERANK_MODEL)


def rebuild():
    docs = [d for chunks in state.files.values() for d in chunks]
    state.store = VectorStore(docs, models()[0]) if docs else None


with st.sidebar:
    st.header("Dataset Assistant")
    page = st.radio("Go to", ["Chat", "Datasets", "Analytics"])
    model = st.selectbox("Model", MODELS)
    top_k = st.slider("Sources per answer", 1, 8, TOP_K)
    min_score = st.slider("Minimum similarity", 0.0, 0.8, MIN_SCORE, 0.05)
    if st.button("Clear conversation"):
        state.chat = []

if not GROQ_API_KEY:
    st.warning("Chat answers are paused until GROQ_API_KEY is added to .env and the app is restarted.")

if page == "Datasets":
    st.title("Datasets")
    uploads = st.file_uploader(
        "Add files",
        type=["csv", "json", "pdf", "txt", "md", "html", "htm", "xlsx", "xls", "docx", "pptx"],
        accept_multiple_files=True,
        max_upload_size=MAX_MB,
        help="Supported: CSV, JSON, Excel, PDF, Word, PowerPoint, TXT, Markdown, and HTML.",
    )
    add, sample = st.columns(2)
    incoming = []
    if add.button("Index files") and uploads:
        incoming = [(u.name, u.getvalue()) for u in uploads]
    if sample.button("Load sample dataset"):
        with SAMPLE_DATA.open("rb") as f:
            incoming = [("college_faq.csv", f.read())]
    if incoming:
        with st.spinner("Reading and indexing"):
            for name, data in incoming:
                try:
                    state.files[name] = load_file(name, data)
                except Exception as error:
                    st.error(str(error))
            rebuild()
    for name in list(state.files):
        info, remove = st.columns([4, 1])
        info.write(f"{name}: {len(state.files[name])} chunks")
        if remove.button("Remove", key=name):
            del state.files[name]
            rebuild()
            st.rerun()

elif page == "Chat":
    st.title("Intelligent AI Dataset Assistant")
    if not state.store:
        st.info("Open Datasets and add a file or load the sample.")
    elif not GROQ_API_KEY:
        st.info("Your dataset is indexed. Add a Groq API key to enable grounded answers.")

    def show(item):
        st.chat_message("user").write(item["q"])
        with st.chat_message("assistant"):
            st.write(item["a"])
            if item["hits"]:
                best = max(h["score"] for h in item["hits"])
                st.progress(min(max(best, 0.0), 1.0), text=f"Retrieval similarity {best:.2f}")
                with st.expander("Source documents"):
                    for n, h in enumerate(item["hits"], 1):
                        st.markdown(f"**S{n}: {h['source']}, {h['location']}** ({h['score']:.2f})")
                        st.text(h["text"])

    for item in state.chat:
        show(item)
    question = st.chat_input("Ask about your data", disabled=not state.store or not GROQ_API_KEY)
    if question:
        try:
            start = time.time()
            with st.spinner("Searching your documents"):
                answer, hits, _ = ask(state.store, models()[1], question, state.chat,
                                      model, top_k=top_k, min_score=min_score)
            state.chat.append({"q": question, "a": answer, "hits": hits, "time": time.time() - start})
            show(state.chat[-1])
        except Exception as error:
            st.error(f"Request failed: {error}")

else:
    st.title("Analytics")
    a, b, c = st.columns(3)
    a.metric("Documents", len(state.files))
    b.metric("Indexed chunks", sum(map(len, state.files.values())))
    c.metric("Questions asked", len(state.chat))
    if state.chat:
        df = pd.DataFrame({
            "Response time (s)": [x["time"] for x in state.chat],
            "Best similarity": [max((h["score"] for h in x["hits"]), default=0) for x in state.chat],
        })
        for column in df:
            st.subheader(column)
            st.line_chart(df[column])
    st.subheader("Ragas evaluation (sample dataset)")
    results_path = PROJECT_DIR / "evaluation" / "results.json"
    if results_path.exists():
        with results_path.open(encoding="utf-8") as f:
            st.table(pd.Series(json.load(f), name="score"))
    else:
        st.info("Run: python -m evaluation.run_eval")
