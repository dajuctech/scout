"""Ingestion pipeline: load -> chunk -> embed -> store in the vector database."""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION,
    DATA_DIR,
    EMBEDDING_MODEL,
)


def _load_file(path: Path):
    if path.suffix.lower() == ".pdf":
        return PyPDFLoader(str(path)).load()  # one Document per page; metadata['page'] is 0-based
    return TextLoader(str(path), encoding="utf-8").load()


def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def get_store():
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def ingest(paths=None):
    files = [Path(p) for p in paths] if paths else list(Path(DATA_DIR).glob("**/*"))
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    store = get_store()
    total = 0
    for path in files:
        if not path.is_file():
            continue
        pages = _load_file(path)
        chunks = splitter.split_documents(pages)
        for c in chunks:
            c.metadata.setdefault("source_file", path.name)  # FR-4: keep the source
        # FR-5: re-ingesting a file replaces its old chunks instead of duplicating
        try:
            store.delete(where={"source_file": path.name})
        except Exception:
            pass
        store.add_documents(chunks)
        total += len(chunks)
        print(f"  {path.name}: {len(chunks)} chunks")
    print(f"Done. {total} chunks stored in '{COLLECTION}'.")
    return total


if __name__ == "__main__":
    import sys

    ingest(sys.argv[1:] or None)
