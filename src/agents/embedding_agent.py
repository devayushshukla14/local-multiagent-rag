import os
import json
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingAgent:
    
    #Generates and stores embeddings for text chunks which were created earlier   
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)

        # where embeddings will be saved
        self.embedding_dir = os.path.join("..", "data", "embeddings")
        os.makedirs(self.embedding_dir, exist_ok=True)

    #Takes the chunk list from parser_agent and returns embeddings.
    def embed_chunks(self, chunks: List[Dict]) -> np.ndarray:
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.model.encode(texts, convert_to_numpy=True)

        return embeddings

    #Saves chunks + embeddings into /data/embeddings/
    def save(self, chunks: List[Dict], embeddings: np.ndarray, filename="chunk_embeddings"):
        # Always resolve to project-root/data/embeddings
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        embedding_dir = os.path.join(project_root, "data", "embeddings")

        os.makedirs(embedding_dir, exist_ok=True)

        save_path = os.path.join(embedding_dir, f"{filename}.npz")

        np.savez(
            save_path,
            chunks=np.array(chunks, dtype=object),
            embeddings=embeddings,
        )

        print(f"[EmbeddingAgent] Saved embeddings → {save_path}")


    def load(self, filename="chunk_embeddings"):      

        load_path = os.path.join(self.embedding_dir, f"{filename}.npz")

        if not os.path.exists(load_path):
            raise FileNotFoundError("No embedding file found. Run embed first.")

        data = np.load(load_path, allow_pickle=True)

        return data["chunks"].tolist(), data["embeddings"]
