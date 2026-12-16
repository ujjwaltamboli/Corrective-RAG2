"""Reusable PDF ingestion and persistent FAISS vector store builder."""

import os
from typing import Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> FastEmbedEmbeddings:
    """Return local FastEmbed embeddings (no external API calls)."""
    return FastEmbedEmbeddings(model_name=model_name)


def load_or_build_faiss(
    pdf_path: str,
    index_dir: str = "./faiss_index",
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    batch_size: int = 64,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> FAISS:
    """
    Load an existing FAISS index from disk if present; otherwise parse the PDF,
    clean Unicode artifacts, ingest in batches to prevent ONNX memory spikes,
    and persist the index to disk.
    """
    embeddings = get_embeddings(embedding_model)

    if os.path.exists(index_dir) and os.listdir(index_dir):
        print(f"Loading cached FAISS index from '{index_dir}'...")
        return FAISS.load_local(
            index_dir,
            embeddings,
            allow_dangerous_deserialization=True,
        )

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"PDF not found at '{pdf_path}'. Place your source PDF in ./documents/ "
            "or pass --pdf <path>."
        )

    print(f"Loading PDF from '{pdf_path}'...")
    pages = PyPDFLoader(pdf_path).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(pages)

    # Strip invalid Unicode encoding artifacts
    for doc in chunks:
        doc.page_content = (
            doc.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
        )

    if not chunks:
        raise ValueError(
            "No text chunks extracted. Verify the PDF has selectable text."
        )

    print(f"Loaded {len(pages)} pages | Created {len(chunks)} chunks.")
    print(f"Building FAISS index in batches of {batch_size}...")

    vector_store = FAISS.from_documents(chunks[:batch_size], embeddings)
    for i in range(batch_size, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        vector_store.add_documents(batch)
        print(
            f"Indexed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks...",
            end="\r",
        )

    os.makedirs(index_dir, exist_ok=True)
    vector_store.save_local(index_dir)
    print(f"\nFAISS index built and saved to '{index_dir}'.")
    return vector_store
