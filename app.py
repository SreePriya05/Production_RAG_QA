"""Local demonstration. The role simulator is for trusted operators only."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from generate_dataset import ROLES
from qa_engine import Index, QAEngine

st.set_page_config(
    page_title="NovaTech | Knowledge desk", page_icon="📚", layout="wide"
)
st.markdown(
    """<style>
[data-testid=stSidebar]{background:#112e3c}
[data-testid=stSidebar] h2,[data-testid=stSidebar] p {color:#ecf6f4}
.block-container{max-width:1150px;padding-top:3rem}
h1,h2,h3 {letter-spacing:-.035em}
[data-testid=stMetric]{border:1px solid #dce6e4;border-radius:14px;padding:16px}
</style>""",
    unsafe_allow_html=True,
)
if not Path("storage/index.json").exists():
    st.error("Run python rag_pipeline.py before starting the desk.")
    st.stop()


@st.cache_resource
def load_index(version):
    return Index()


index = load_index(Path("storage/index.json").stat().st_mtime_ns)
with st.sidebar:
    st.header("NovaTech")
    st.caption("KNOWLEDGE DESK   /   LOCAL DEMO")
    role = st.selectbox("Simulated role", ROLES)
    backend = st.selectbox("Answer engine", ["offline", "cohere"])
    st.divider()
    st.write(
        "Local role simulator for trusted reviewers. Changing roles clears the active trace."
    )
    st.caption("MiniLM · BM25 · Chroma")
identity = (role, backend, index.collection.name)
if st.session_state.get("identity") != identity:
    st.session_state.clear()
    st.session_state.identity = identity

rows = list(index.view(role)[0].values())
st.caption(f"WORKSPACE   /   {role.replace('_', ' ').upper()}")
st.title("Company knowledge")
ask, trace, library, quality = st.tabs(
    ["Ask a question", "Request trace", "Source library", "Evaluation"]
)
with ask:
    st.write("Search policies, handbooks and reports available to your role.")
    with st.form("ask"):
        question = st.text_input(
            "Question", value="What was Q3 revenue?", max_chars=450
        )
        submit = st.form_submit_button("Find answer", type="primary")
    if submit and question.strip():
        with st.spinner("Checking authorised sources…"):
            answer = QAEngine(index, backend).ask(question, role)
            st.session_state.trace = json.loads(
                Path("logs", answer["trace_id"] + ".json").read_text()
            )
    record = st.session_state.get("trace")
    if record:
        st.caption(record["question"])
        if record["error"]:
            st.error(
                "Provider error. Check the API key, quota and network or switch to offline."
            )
        elif record["grounded"]:
            st.success(record["answer"])
        else:
            st.info(record["answer"])
        for cite in record["citations"]:
            with st.container(border=True):
                st.markdown(f"**[{cite['ref']}] {cite['title']}**")
                st.text(cite["excerpt"])
                st.caption(cite["chunk_id"])
        st.caption(record["trace_id"] + f"  ·  {record['latency']['total_ms']:.0f} ms")
with trace:
    if not record:
        st.info("Ask a question to inspect its trace.")
    else:
        st.code(record["trace_id"])
        st.json(record["filters"])
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        k: h[k]
                        for k in [
                            "chunk_id",
                            "heading_path",
                            "semantic",
                            "keyword",
                            "rrf",
                        ]
                    }
                    for h in record["retrieved"]
                ]
            ),
            hide_index=True,
        )
        st.bar_chart(
            {k: v for k, v in record["latency"].items() if k != "total_ms"},
            horizontal=True,
        )
        with st.expander("Prompt and authorised evidence"):
            st.json(
                record["prompt"] or {"engine": "Local extractive QA, no remote prompt"}
            )
            st.json(record["retrieved"])
        st.json({k: record[k] for k in ["answer", "citations", "grounded", "latency"]})
with library:
    dept = st.selectbox("Department", ["All"] + sorted({r["department"] for r in rows}))
    for doc in sorted({r["doc_id"] for r in rows if dept in ["All", r["department"]]}):
        subset = [r for r in rows if r["doc_id"] == doc]
        with st.expander(subset[0]["title"] + " · " + subset[0]["sensitivity"]):
            for h in subset:
                st.caption(h["heading_path"] + " / " + h["chunk_id"])
                st.text(h["text"])
with quality:
    path = Path("reports/offline/metrics.json")
    if path.exists():
        st.subheader("Offline benchmark")
        st.caption("40 synthetic cases across eight roles · saved evaluation run")
        scores = json.loads(path.read_text())
        limits = json.loads(Path("evals/thresholds.json").read_text())
        columns = st.columns(4)
        for col, k in zip(columns, ["recall@5", "correctness", "leak_rate", "p95_ms"]):
            col.metric(
                k, f"{scores[k]:.1%}" if not k.endswith("ms") else f"{scores[k]:.0f} ms"
            )
        st.dataframe(
            pd.DataFrame(
                [
                    dict(
                        metric=k,
                        observed=round(v, 4),
                        gate=("<=" if k.endswith("ms") or k == "leak_rate" else ">=")
                        + str(limits[k]),
                    )
                    for k, v in scores.items()
                ]
            ),
            hide_index=True,
        )
    else:
        st.info("Run python -m evals.run to build a report.")
