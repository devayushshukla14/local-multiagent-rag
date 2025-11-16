import os
from typing import List, Dict, Any, Optional
from gpt4all import GPT4All


class LLMReasoningAgent:

    def __init__(
        self,
        model_path: str,
        system_prompt: Optional[str] = None,
        max_context_chunks: int = 5,
        max_response_tokens: int = 256,
    ):
        if GPT4All is None:
            raise ImportError("Install gpt4all using: pip install gpt4all")

        # Convert to absolute path & validate
        full_path = os.path.abspath(model_path)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Model file not found at: {full_path}")

        # Extract folder and filename for old GPT4All API
        folder = os.path.dirname(full_path)
        filename = os.path.basename(full_path)

        # Load local GGUF model (old GPT4All API requires this pattern)
        self.model = GPT4All(
            filename,
            model_path=folder,
            allow_download=False
        )

        # System prompt (default)
        self.system_prompt = system_prompt or (
            "You are a helpful assistant. Use the document excerpts to answer. "
            "If the answer is not in the provided context, say 'I don't know.'"
        )

        self.max_context_chunks = max_context_chunks
        self.max_response_tokens = max_response_tokens

    def _build_prompt(self, query, retrieved_chunks):
        # Combine only the clean text (no chunk labels)
        context = "\n\n".join(
            [c.get("text", "") for c in retrieved_chunks[:self.max_context_chunks]]
        )

        prompt = (
            "You are an assistant that extracts answers from the provided text.\n\n"
            "Read the context carefully, then answer the question.\n"
            "Keep the answer short and factual.\n\n"
            "If the answer is missing, respond with: I don't know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )

        return prompt


    def generate_answer(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        prompt = self._build_prompt(query, retrieved_chunks)

        try:
            raw_output = self.model.generate(prompt, streaming=False)
        except TypeError:
            raw_output = self.model.generate(prompt)

        # Convert to string
        if raw_output is None:
            answer = ""
        elif isinstance(raw_output, str):
            answer = raw_output
        else:
            answer = str(raw_output)

        answer = answer.strip()

        return {"answer": answer, "raw": raw_output, "prompt": prompt}
