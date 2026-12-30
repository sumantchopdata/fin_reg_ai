#%%
# function for retrieval

import faiss
import streamlit as st

from src.config import FAISS_INDEX, FILENAME_INDEX, TITLE_INDEX

@st.cache_resource
def load_faiss_index(config=None):
    index_paths = {
        None: FAISS_INDEX,
        "filename": FILENAME_INDEX,
        "title": TITLE_INDEX
    }

    if config not in index_paths:
        raise ValueError(f"Unknown index configuration: {config}")

    index_path = index_paths[config]

    if not index_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {index_path}"
        )

    return faiss.read_index(str(index_path))


def retrieve_vectors(query_embedding, index, k=3):
    _, I = index.search(query_embedding, k)
    return I.tolist()[0]


def retrieve_chunks(chunk_list, I):
    """
    chunk_list: list of chunks in the same order used to build FAISS index
    I: FAISS vector positions
    """

    return [
        chunk_list[i]
        for i in I
        if 0 <= i < len(chunk_list)
    ]