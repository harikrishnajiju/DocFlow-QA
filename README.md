# DocFlow QA 🚀

DocFlow QA is a production-grade, local-first document question-answering system designed for privacy, speed, and reliability. It features a robust RAG (Retrieval-Augmented Generation) pipeline with built-in benchmarking to compare different chunking strategies using Ragas.

## 🌟 Key Features

- **Local-First Embeddings**: Uses `all-MiniLM-L6-v2` via `sentence-transformers` for high-performance, local vector generation.
- **Hybrid LLM Support**: Primary support for OpenAI (GPT-4o) with an automatic failover to **Ollama (Llama 3)** for local inference.
- **Advanced Benchmarking**: Integrated evaluation harness using **Ragas** to compare metrics like Faithfulness and Answer Relevancy across different chunk sizes.
- **FastAPI Backend**: Fully asynchronous I/O with SQLAlchemy and `aiosqlite`.
- **Minimalist UI**: A clean, responsive black-and-white interface for document ingestion, querying, and performance analysis.

## 🏗️ Tech Stack

- **Backend**: Python 3.13, FastAPI, Pydantic v2
- **Vector Store**: FAISS
- **Embeddings**: SentenceTransformers
- **Evaluation**: Ragas, Datasets
- **Database**: SQLite (via aiosqlite/SQLAlchemy)
- **UI**: Vanilla HTML5/CSS3/JS

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.13+
- [Ollama](https://ollama.com/) (Optional, for local LLM fallback)
- OpenAI API Key (For cloud inference and Ragas evaluation)

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/docflow.git
cd docflow

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration
Create a `.env` file in the root directory (refer to `.env.example`):
```env
OPENAI_API_KEY=sk-...
API_KEY=your_internal_api_key
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3
```

### 4. Running the Application
```bash
uvicorn main:app --reload --port 8001
```
Access the UI at: `http://localhost:8001`

## 📊 Evaluation & Benchmarking

DocFlow allows you to test your RAG pipeline against two different chunking strategies (e.g., 256 vs 512 tokens).
1. **Ingest** a document.
2. Go to the **Benchmark** section.
3. Click **Run Comparison**.
4. DocFlow will generate answers using both strategies and use Ragas (GPT-4o-mini as a judge) to determine the winner based on Faithfulness, Relevancy, and Context Precision.

## 🛡️ Security & Privacy
- Documents are processed locally.
- Vector indices are stored in the `data/` directory.
- The system defaults to local LLMs (Ollama) if OpenAI is unavailable, ensuring maximum uptime and data sovereignty.

## 📄 License
MIT License
