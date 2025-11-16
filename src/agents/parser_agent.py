import os
import json
from pathlib import Path
from PyPDF2 import PdfReader
from docx import Document

class DocumentParserAgent:

    def __init__(self, chunk_size=500, chunk_overlap=50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # File Type Detection and calling relevant functions
    def parse(self, file_path):
        ext = Path(file_path).suffix.lower()

        if ext == ".pdf":
            text = self._parse_pdf(file_path)
        elif ext == ".txt":
            text = self._parse_txt(file_path)
        elif ext == ".docx":
            text = self._parse_docx(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        cleaned = self._clean_text(text)
        chunks = self._chunk_text(cleaned)

        return chunks

    # Extractors for different file type 
    def _parse_pdf(self, file_path):
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text

    def _parse_txt(self, file_path):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    def _parse_docx(self, file_path):
        doc = Document(file_path)
        text = "\n".join([p.text for p in doc.paragraphs])
        return text

    # Cleaning 
    def _clean_text(self, text):
        text = text.replace("\t", " ")
        text = " ".join(text.split())
        return text.strip()

    # Recursive Chunking
    def _chunk_text(self, text):
        chunks = []
        words = text.split()

        start = 0
        while start < len(words):
            end = start + self.chunk_size
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            chunks.append({
                "chunk_id": len(chunks),
                "text": chunk_text
            })

            start += self.chunk_size - self.chunk_overlap

        return chunks

    # Saving Chunks
    def save_chunks(self, chunks, output_path):
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2)
