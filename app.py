"""Interactive Streamlit Demo UI for Corrective RAG (CRAG)."""

import streamlit as st

from src.crag_groq import ask_groq_crag, build_groq_crag_app
from src.crag_hybrid_local import LocalHybridCRAG

st.set_page_config(
    page_title="Corrective RAG (CRAG) Assistant",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Corrective RAG (CRAG) Knowledge Assistant")
st.caption(
    "Stateful LangGraph & Hybrid Cross-Encoder RAG with Relevance Grading, "
    "Web Search Fallback, and Sentence-Level Knowledge Refinement."
)

with st.sidebar:
    st.header("⚙️ Pipeline Configuration")
    mode = st.radio(
        "Execution Backend",
        ["Cloud Tiered (Groq + LangGraph + Tavily)", "100% Local (Cross-Encoder + Ollama + DuckDuckGo)"],
    )
    pdf_path = st.text_input("Source PDF Path", value="./documents/ML Book.pdf")
    index_dir = st.text_input("FAISS Index Directory", value="./faiss_ml_book_index")

    if mode.startswith("Cloud"):
        lower_th = st.slider("Lower Threshold (Web Fallback)", 0.1, 0.6, 0.4, 0.05)
        upper_th = st.slider("Upper Threshold (Direct Keep)", 0.5, 0.95, 0.7, 0.05)
    else:
        lower_th = st.slider("Lower Threshold (β)", -1.0, 0.0, -0.99, 0.05)
        upper_th = st.slider("Upper Threshold (α)", 0.0, 1.0, 0.59, 0.05)

question = st.text_input(
    "Ask a Machine Learning question:",
    placeholder="e.g., What is the difference between an estimator and a transformer in Scikit-Learn?",
)

if st.button("Run Corrective RAG", type="primary") and question.strip():
    with st.spinner("Retrieving, grading chunks, refining context, and generating answer..."):
        try:
            if mode.startswith("Cloud"):
                app = build_groq_crag_app(
                    pdf_path=pdf_path,
                    index_dir=index_dir,
                    lower_th=lower_th,
                    upper_th=upper_th,
                )
                res = ask_groq_crag(app, question.strip())
            else:
                engine = LocalHybridCRAG(
                    pdf_path=pdf_path,
                    index_dir=index_dir,
                    upper_threshold=upper_th,
                    lower_threshold=lower_th,
                )
                res = engine.ask(question.strip())

            m1, m2, m3 = st.columns(3)
            m1.metric("CRAG Verdict", res.get("verdict", "N/A"))
            m2.metric("Chunk Scores", str(res.get("doc_scores", [])))
            m3.metric("Web Fallback Query", res.get("web_query") or "Not triggered")

            st.subheader("Final Grounded Answer")
            st.markdown(res.get("answer", ""))

            with st.expander("🔍 Inspect Refined Context Fed to Generator"):
                st.text(res.get("refined_context") or "[Empty Context]")

        except Exception as exc:
            st.error(f"Pipeline execution error: {exc}")
