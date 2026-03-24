# 🛡️ AI-RAG Solutions Laboratory

A comprehensive engineering environment for developing and testing **Retrieval-Augmented Generation (RAG)** systems across diverse industries.

## 🚀 Overview
This repository serves as a technical proof-of-concept for high-precision AI applications. By leveraging **Vector Databases** and **Large Language Models (LLMs)**, these tools transform unstructured domain knowledge into actionable intelligence.

## 🏗️ Core Architectures
- **BrokerShield (Insurance):** Automates the extraction of Deductibles, Premiums, and Limits from 40+ page policies with source-grounded verification.
- **RAG Doctor (Healthcare):** A specialized assistant designed to query medical documentation while maintaining strict context isolation.
- **3D Tech-Support:** A troubleshooting agent for additive manufacturing hardware, utilizing semantic search for technical manuals.

## 🛠️ Tech Stack
- **Inference Engine:** Llama 3.3 (70B) via Groq LPU.
- **Vector Infrastructure:** ChromaDB (Persistent Vector Store).
- **Orchestration:** Python (uv), Streamlit, and PyPDF.
- **Reasoning:** Chain-of-Thought (CoT) prompting to minimize hallucinations.

## 📋 Engineering Highlights
- **Semantic Metadata Filtering:** Ensures data privacy and isolation between different user sessions.
- **Source-Grounded Responses:** Every AI output is mapped back to a specific page/paragraph in the source PDF.
- **Efficient Ingestion:** Custom scripts for cleaning and chunking complex technical documentation.