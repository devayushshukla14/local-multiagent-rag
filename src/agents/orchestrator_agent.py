import os
import numpy as np

from agents.parser_agent import DocumentParserAgent
from agents.embedding_agent import EmbeddingAgent
from agents.vectorstore_agent import VectorStoreAgent
from agents.retriever_agent import RetrieverAgent
from agents.llm_agent import LLMReasoningAgent


class OrchestratorAgent:
    def __init__(
        self,
        model_path="../../data/model/phi-2.Q4_K_M.gguf",
        index_path="../../data/vectorstore/faiss.index",
        embeddings_dir="../../data/embeddings",
        max_context_chunks=4,
    ):
        self.parser = DocumentParserAgent()
        self.embedder = EmbeddingAgent(embedding_dir=embeddings_dir)
        self.model_path = model_path
        self.index_path = index_path
        self.max_context_chunks = max_context_chunks

        # LLM (loaded once)
        self.llm = LLMReasoningAgent(
            model_path=self.model_path,
            max_context_chunks=self.max_context_chunks
        )

    # Index a document end-to-end

    def index_document(self, pdf_path: str, name: str = "document"):
        # Parse
        chunks = self.parser.parse(pdf_path)

        # Embed
        embeddings = self.embedder.embed_chunks(chunks)

        # Save embeddings
        save_path = self.embedder.save(chunks, embeddings, filename=f"{name}_embeddings")

        # Build fresh vectorstore
        dim = embeddings.shape[1]
        vs = VectorStoreAgent(dim=dim, index_path=self.index_path)

        ids = list(range(len(chunks)))
        vs.add(ids, embeddings, chunks)

        return {
            "chunks": chunks,
            "embeddings": embeddings,
            "save_path": save_path,
            "dim": dim,
        }

    # RAG pipeline
    def ask(self, query: str, top_k=3):
        dim = None

        # Load embeddings to infer dimension
        # (not needed if you stored it on init)
        for f in os.listdir(self.embedder.embedding_dir):
            if f.endswith(".npz"):
                data = np.load(os.path.join(self.embedder.embedding_dir, f), allow_pickle=True)
                dim = data["embeddings"].shape[1]
                break

        if dim is None:
            raise ValueError("No embeddings found. Index a document first!")

        # Init retriever
        retriever = RetrieverAgent(
            dim=dim,
            embedder=self.embedder,
            index_path=self.index_path,
            top_k=top_k
        )

        # Retrieve chunks
        retrieved = retriever.retrieve(query)

        # Run LLM
        answer = self.llm.generate_answer(query, retrieved)

        return {
            "query": query,
            "chunks": retrieved,
            "answer": answer["answer"],
            "raw": answer["raw"]
        }
