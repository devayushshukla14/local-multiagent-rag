# Multi-Agent RAG Pipeline for Document Retrieval & Q/A (CPU-Only, No Cloud, No paid APIs)

A fully local Retrieval-Augmented Generation (RAG) system built to run **entirely on CPU** with **no GPU**, **no cloud**, and **no paid APIs** and better yet **no privacy issues**.  
Designed as a modular, multi-agent architecture capable of parsing documents, generating embeddings, storing vectors, retrieving relevant context, and running LLM inference locally using quantized GGUF models.

This project demonstrates how modern LLM workflows can work even on **old laptops** with limited RAM.

## What I Used
### Models & AI Libraries
**Sentence Transformers** (`all-MiniLM-L6-v2`) for CPU-friendly embeddings  
**GPT4All** for running quantized GGUF LLMs locally  
**Phi-2 (GGUF quantized model)** for reasoning and answering  
**FAISS (CPU version)** for fast nearest-neighbor search  

### Python & Data Processing
**Python 3.9+**
**PyPDF2** / **python-docx** for document parsing  
**NumPy** for vector operations  
**JSON** for saving metadata & embeddings  


## Why I Built This
I created this project to explore whether I could leverage LLMs and retrieval systems on my old laptop with **no GPU**, **8GB RAM**, and **zero cloud services**. (I did not want to pay a single penny).
I wanted to learn how to build a RAG pipeline from scratch without relying on LangChain or external APIs ,still a work in progress and I ran out of time so was not able to build a UI for this, but worked nicely for me 







