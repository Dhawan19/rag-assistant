"""Semantic search followed by Cross-Encoder reranking."""
from config import FETCH_K, MIN_SCORE, TOP_K


def retrieve(store, reranker, query, top_k=TOP_K, min_score=MIN_SCORE):
    hits = [(d, s) for d, s in store.search(query, FETCH_K) if s >= min_score]
    if not hits:
        return []
    ranks = reranker.predict([(query, d.page_content) for d, _ in hits])
    order = sorted(zip(hits, ranks), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {"text": d.page_content, "source": d.metadata["source"],
         "location": d.metadata["location"], "score": s}
        for (d, s), _ in order
    ]
