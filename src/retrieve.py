"""Retrieval: find the most relevant chunks and format them with source labels."""
from src.config import MIN_SCORE, TOP_K
from src.ingest import get_store


def search(query, k=TOP_K):
    store = get_store()
    # relevance score is ~0..1, higher = more relevant. The exact scale depends on the
    # distance metric, so tune MIN_SCORE in config.py for your data.
    hits = store.similarity_search_with_relevance_scores(query, k=k)
    return [(doc, score) for doc, score in hits if score >= MIN_SCORE]


def format_context(hits):
    blocks, sources = [], []
    for doc, _score in hits:
        src = doc.metadata.get("source_file", "?")
        page = doc.metadata.get("page")
        label = src + (f" p.{page + 1}" if isinstance(page, int) else "")  # +1: pages are 0-based
        blocks.append(f"[{label}]\n{doc.page_content}")
        sources.append(label)
    return "\n\n".join(blocks), sources
