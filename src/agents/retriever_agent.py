import numpy as np
from typing import List, Dict, Any
from agents.embedding_agent import EmbeddingAgent
from agents.vectorstore_agent import VectorStoreAgent


class RetrieverAgent:

    def __init__(
        self,
        dim: int,
        embedder: EmbeddingAgent = None,
        index_path: str = "../data/vectorstore/faiss.index",
        top_k: int = 3,
    ):
        self.embedder = embedder if embedder is not None else EmbeddingAgent()
        self.vstore = VectorStoreAgent(dim=dim, index_path=index_path)
        self.top_k = top_k

    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:

        k = top_k or self.top_k

        query_emb = self.embedder.model.encode([query], convert_to_numpy=True)[0]
        results = self.vstore.query(query_emb, top_k=k)
        cleaned = []
        for r in results:
            doc = r.get("doc", {}) or {}
            cleaned.append({
                "score": r["score"],
                "chunk_id": r["id"],
                "text": doc.get("text", ""),
                "source": doc.get("source", "unknown"),
                "page": doc.get("page", None),
                "chunk_index": doc.get("chunk_index", None),
            })

        return cleaned
