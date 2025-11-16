import os
import json
from typing import List, Optional, Dict, Any
import numpy as np
import faiss

# Helper utility
def _ensure_dir(path: str):
    #Create directory if it does not exist
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


class FaissVectorStore:
    """
    Stores embeddings in a FAISS index
    Metadata is stored separately in metadata.json
    """
    def __init__(self, dim: int, index_path: str = "../data/vectorstore/faiss.index"):
        self.dim = dim
        self.index_path = index_path
        self.index = None
        self.id_map: List[int] = []  # FAISS index → our chunk IDs

        _ensure_dir(index_path)

        # Load existing index if present
        if os.path.exists(self.index_path):
            try:
                self.load(self.index_path)
                print(f"[FAISS] Loaded index from {self.index_path}")
            except Exception as e:
                print("[FAISS] Failed to load index, creating new one:", e)
                self._init_index()
        else:
            self._init_index()

    def _init_index(self):
        #Create a new FAISS index
        self.index = faiss.IndexFlatIP(self.dim)  # cosine similarity via inner product
        self.id_map = []

    def add_embeddings(self, ids: List[int], embeddings: np.ndarray, docs: List[Dict]):
        #Add embeddings + metadata
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        # Normalize for cosine similarity
        embeddings = embeddings.astype(np.float32)
        faiss.normalize_L2(embeddings)

        # Add vectors to FAISS
        self.index.add(embeddings)
        self.id_map.extend([int(i) for i in ids])

        # Save metadata
        meta_path = os.path.join(os.path.dirname(self.index_path), "metadata.json")

        metadata = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)

        for chunk_id, doc in zip(ids, docs):
            metadata[str(chunk_id)] = doc

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

    def query_by_embedding(self, query_embedding: np.ndarray, top_k: int = 5):
        #Return top-k closest chunks
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        query_embedding = query_embedding.astype(np.float32)
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, top_k)

        # Load metadata
        meta_path = os.path.join(os.path.dirname(self.index_path), "metadata.json")
        metadata = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)

        hits = []
        for score_list, idx_list in zip(scores, indices):
            for score, idx in zip(score_list, idx_list):
                if idx < 0 or idx >= len(self.id_map):
                    continue
                chunk_id = self.id_map[idx]
                hits.append({
                    "id": chunk_id,
                    "score": float(score),
                    "doc": metadata.get(str(chunk_id))
                })

        return hits
        
    #Save FAISS index + id map
    def save(self, path: Optional[str] = None):
    # Always resolve to project_root/data/vectorstore/...
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        
        # If user passed path=None, use default index_path (relative to project root)
        default_path = os.path.join(project_root, "data", "vectorstore", "faiss.index")
        path = os.path.abspath(path or default_path)

        # Ensure vectorstore directory exists
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, path)

        # Save ID map in same folder
        idmap_path = os.path.join(os.path.dirname(path), "id_map.json")
        with open(idmap_path, "w", encoding="utf-8") as f:
            json.dump(self.id_map, f)

        print(f"[FAISS] Saved index to {path}")



    def load(self, path: Optional[str] = None):
        #Load FAISS index + id map
        path = path or self.index_path
        self.index = faiss.read_index(path)

        id_map_path = os.path.join(os.path.dirname(path), "id_map.json")
        if os.path.exists(id_map_path):
            with open(id_map_path, "r", encoding="utf-8") as f:
                self.id_map = json.load(f)
        else:
            self.id_map = []

        self.dim = self.index.d
        print(f"[FAISS] Loaded index (dim={self.dim})")

    def info(self):
        return {
            "ntotal": int(self.index.ntotal),
            "dim": self.dim
        }


# Wrapper for consistency
class VectorStoreAgent:
        
    def __init__(self, dim: int, index_path: str = "../data/vectorstore/faiss.index"):
        self.store = FaissVectorStore(dim=dim, index_path=index_path)

    def add(self, ids: List[int], embeddings: np.ndarray, docs: List[Dict]):
        self.store.add_embeddings(ids, embeddings, docs)
        self.store.save()

    def query(self, query_embedding: np.ndarray, top_k: int = 5):
        return self.store.query_by_embedding(query_embedding, top_k)

    def info(self):
        return self.store.info()
