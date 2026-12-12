"""In-memory FAISS index using cosine similarity."""
import faiss


class VectorStore:
    def __init__(self, docs, embedder):
        self.docs, self.embedder = docs, embedder
        vectors = embedder.encode([d.page_content for d in docs])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query, k):
        scores, ids = self.index.search(self.embedder.encode([query]), min(k, len(self.docs)))
        return [(self.docs[i], float(s)) for s, i in zip(scores[0], ids[0])]
