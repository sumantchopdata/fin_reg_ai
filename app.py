import json
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Financial Regulation Assistant",
    page_icon="📚",
    layout="wide",
)

# ---------------------------------------------------------------------
# Imports from the project's existing modules
# ---------------------------------------------------------------------
from src.embed import get_embedding_model, load_chunk_from_json
from src.llm import ask_llm
from src.prompting import user_prompt
from src.retrieve import load_faiss_index

# The retrieval sweep script contains the same retrieval functions used
# during evaluation. Keep this file in the project root and name it
# final_retrieval_sweep_fixed.py.
from scripts.final_retrieval_sweep_fixed import (
    CANDIDATE_K,
    CURRENT_MAX_CHUNKS,
    CURRENT_NEW_BONUS,
    CURRENT_REPEAT_PENALTY,
    CURRENT_RRF_K,
    ROOT,
    TOP_K,
    fuse_rankings,
    precompute_rankings,
    select_chunks,
)

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------
# Cached resources and configuration
# ---------------------------------------------------------------------
@st.cache_resource
def get_cached_embedding_model():
    return get_embedding_model()


@st.cache_data
def load_retrieval_config():
    """Load the selected sweep configuration, or use script defaults."""
    config_path = ROOT / "config/retrieval/best_config.json"

    defaults = {
        "rrf_k": CURRENT_RRF_K,
        "max_chunks": CURRENT_MAX_CHUNKS,
        "new_bonus": CURRENT_NEW_BONUS,
        "repeat_penalty": CURRENT_REPEAT_PENALTY,
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
    }

    if not config_path.exists():
        return defaults, False

    try:
        with config_path.open("r", encoding="utf-8") as file:
            saved_config = json.load(file)

        # Only take parameters used by the runtime retrieval functions.
        for key in ("rrf_k", "max_chunks", "new_bonus", "repeat_penalty"):
            if key not in saved_config:
                raise ValueError(f"Missing '{key}' in {config_path}")

        return {
            **defaults,
            **{
                key: saved_config[key]
                for key in (
                    "rrf_k",
                    "max_chunks",
                    "new_bonus",
                    "repeat_penalty",
                    "top_k",
                    "candidate_k",
                )
                if key in saved_config
            },
        }, True

    except Exception as exc:
        st.warning(
            f"Could not read {config_path}: {exc}. "
            "Using the retrieval script's default parameters."
        )
        return defaults, False


@st.cache_data
def load_chunks():
    return load_chunk_from_json(ROOT / "data/vector_db/merged.json")


@st.cache_resource
def load_indexes():
    # The baseline and title-augmented indexes must have been built from
    # the same merged chunk ordering.
    baseline_index = load_faiss_index()
    title_index = load_faiss_index("title")
    return baseline_index, title_index


def retrieve_for_query(query, chunks, baseline_index, title_index, model, config):
    """
    Run the application's runtime version of the evaluated retrieval flow:
    dual-index search -> RRF fusion -> multi-document diversity selection.
    """
    question = {
        "id": "APP_QUERY",
        "question": query,
    }

    rankings = precompute_rankings(
        questions=[question],
        baseline_index=baseline_index,
        title_index=title_index,
        model=model,
        chunks=chunks,
    )

    candidates = fuse_rankings(
        question_id="APP_QUERY",
        cache=rankings,
        chunks=chunks,
        rrf_k=int(config["rrf_k"]),
    )

    selected = select_chunks(
        question=question,
        candidates=candidates,
        config={
            "rrf_k": int(config["rrf_k"]),
            "max_chunks": int(config["max_chunks"]),
            "new_bonus": float(config["new_bonus"]),
            "repeat_penalty": float(config["repeat_penalty"]),
        },
        use_diversity=True,
    )

    # The retrieval sweep returns candidate records; the LLM prompt expects
    # the original chunk dictionaries.
    return [item["chunk"] for item in selected]


def build_citations(answer, retrieved_chunks):
    source_lookup = {
        f"C{i}": chunk
        for i, chunk in enumerate(retrieved_chunks, start=1)
    }

    citations = []
    invalid_ids = []

    for source_id in answer.citation_ids:
        chunk = source_lookup.get(source_id)

        if chunk is None:
            invalid_ids.append(source_id)
            continue

        citation = (
            f"**{source_id}** — {chunk.get('document_name', 'Unknown document')}, "
            f"page(s) {chunk.get('page_numbers', 'Not specified')} "
            f"(Chunk {chunk.get('chunk_id', 'Unknown')})"
        )

        if citation not in citations:
            citations.append(citation)

    return citations, invalid_ids


# ---------------------------------------------------------------------
# Application UI
# ---------------------------------------------------------------------

st.title("Financial Regulation Assistant")
st.subheader(
    "Ask questions about financial regulation, banking models, "
    "model risk management and accounting standards."
)

st.info(
    "Educational and research support only. Responses are generated by an "
    "AI system and should not be treated as regulatory, legal or accounting advice."
)

# Show the supported corpus based on the PDFs present in the project.
st.markdown("### 📃 Supported documents")

documents_dir = ROOT / "data/raw_pdfs"
if documents_dir.exists():
    document_names = sorted(
        path.name for path in documents_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    if document_names:
        columns = st.columns(min(3, len(document_names)))
        for index, document in enumerate(document_names):
            with columns[index % len(columns)]:
                st.markdown(f"- {document}")
    else:
        st.caption("No PDF files found in data/raw_pdfs.")
else:
    st.caption("The data/raw_pdfs directory was not found.")

examples = [
    "When using a third-party vendor model, what validation activities is the bank still expected to perform before relying on the model?",
    "Why do the EBA Guidelines require institutions to calculate observed one-year default rates at least quarterly?",
    "When is the look-through approach required for determining market risk capital for an investment fund?",
    "When may a bank apply a downward adjustment to the long-run average default rate during PD calibration?",
    "Why should model validators be organisationally independent from model developers?",
]

st.markdown("### 💬 Try asking")
example_columns = st.columns(len(examples))

for column, example in zip(example_columns, examples):
    with column:
        if st.button(example, use_container_width=True):
            st.session_state["query"] = example

query = st.text_area(
    "Ask a question",
    key="query",
    height=100,
    placeholder="Enter a question about one or more of the supported regulatory documents...",
)

search_clicked = st.button(
    "Search",
    type="primary",
    use_container_width=True,
    disabled=not query.strip(),
)

if search_clicked:
    try:
        with st.status("Processing your question...", expanded=True) as status:
            st.write("🔹 Loading regulatory chunks and retrieval resources")
            chunks = load_chunks()
            baseline_index, title_index = load_indexes()
            model = get_cached_embedding_model()
            config, loaded_saved_config = load_retrieval_config()

            # Basic consistency checks prevent silently retrieving the wrong
            # chunks if an index and merged.json are out of sync.
            if baseline_index.ntotal != len(chunks):
                raise ValueError(
                    "Baseline FAISS index size does not match merged.json: "
                    f"{baseline_index.ntotal} vectors vs {len(chunks)} chunks."
                )

            if title_index.ntotal != len(chunks):
                raise ValueError(
                    "Title FAISS index size does not match merged.json: "
                    f"{title_index.ntotal} vectors vs {len(chunks)} chunks."
                )

            st.write("🔹 Searching baseline and title-augmented FAISS indexes")
            retrieved_chunks = retrieve_for_query(
                query=query.strip(),
                chunks=chunks,
                baseline_index=baseline_index,
                title_index=title_index,
                model=model,
                config=config,
            )

            if not retrieved_chunks:
                raise RuntimeError("The retrieval pipeline returned no chunks.")

            st.write("🔹 Preparing the source-labelled context")
            prompt = user_prompt(retrieved_chunks, query.strip())

            st.write("🔹 Generating a structured answer with Gemini")
            answer = ask_llm(prompt)

            citations, invalid_ids = build_citations(answer, retrieved_chunks)

            st.session_state["answer"] = answer
            st.session_state["retrieved_chunks"] = retrieved_chunks
            st.session_state["citations"] = citations
            st.session_state["invalid_citation_ids"] = invalid_ids
            st.session_state["last_query"] = query.strip()
            st.session_state["retrieval_config"] = config
            st.session_state["loaded_saved_config"] = loaded_saved_config

            status.update(
                label="✅ Answer generated",
                state="complete",
                expanded=False,
            )

    except Exception as exc:
        st.error("The query could not be completed.")
        st.exception(exc)


# ---------------------------------------------------------------------
# Display the latest answer outside the Search button block so that
# Streamlit reruns do not make the answer disappear.
# ---------------------------------------------------------------------

if "answer" in st.session_state:
    answer = st.session_state["answer"]
    retrieved_chunks = st.session_state["retrieved_chunks"]

    st.divider()
    st.caption(f"Question: {st.session_state.get('last_query', '')}")

    st.markdown("### 📄 Summary")
    st.markdown(answer.executive_summary)

    st.markdown("### 🔍 Technical explanation")
    st.markdown(answer.technical_explanation)

    st.markdown("### 📚 Sources")
    citations = st.session_state.get("citations", [])

    if citations:
        for citation in citations:
            st.markdown(f"- {citation}")
    else:
        st.warning(
            "The model did not return any valid supporting source IDs. "
            "Treat the answer as unsupported by the displayed retrieved evidence."
        )

    invalid_ids = st.session_state.get("invalid_citation_ids", [])
    if invalid_ids:
        st.error(
            "The model returned citation IDs that were not present in the "
            f"retrieved context: {', '.join(invalid_ids)}"
        )

    st.markdown("### 🎯 Model confidence")
    confidence = answer.confidence

    if confidence == "High":
        st.success("High")
    elif confidence == "Medium":
        st.warning("Medium")
    else:
        st.error("Low")

    config = st.session_state.get("retrieval_config", {})
    config_source = (
        "selected parameter-sweep configuration"
        if st.session_state.get("loaded_saved_config")
        else "fallback defaults from the retrieval script"
    )

    with st.expander("⚙️ Retrieval configuration"):
        st.caption(f"Configuration source: {config_source}")
        st.json(config)

    with st.expander("🧩 Retrieved chunks"):
        for index, chunk in enumerate(retrieved_chunks, start=1):
            st.markdown(f"#### C{index} — Chunk {chunk.get('chunk_id', 'Unknown')}")
            st.write(f"**Document:** {chunk.get('document_name', 'Unknown')}")
            st.write(f"**Pages:** {chunk.get('page_numbers', 'Not specified')}")
            st.markdown(chunk.get("text", ""))

st.divider()
st.caption(
    "This assistant can retrieve incomplete or irrelevant passages and may "
    "omit important regulatory conditions. Always verify material conclusions "
    "against the original source documents."
)
