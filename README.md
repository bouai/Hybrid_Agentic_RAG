# Delaware Assignment: Hybrid Agentic RAG System

A production-ready SEC 10-K financial analysis system combining **Semantic Chunking**, **Vector Search**, and **Agentic AI** for intelligent document querying.

---

## What is this Application?

This project is a robust, extensible platform for analyzing SEC 10-K filings using state-of-the-art Retrieval-Augmented Generation (RAG) and agentic workflows. It enables users to ask complex financial and strategic questions about companies, leveraging semantic chunking, vector search, and advanced LLMs for accurate, context-rich answers.

---

## Key Features

- **Semantic Chunking**: Documents are split by meaning, not arbitrary length, preserving financial and tabular integrity.
- **Hybrid RAG + Agentic Workflow**: Combines vector search (ChromaDB) with agentic decision logic (LangGraph).
- **Graceful Degradation**: Multi-layered error handling and fallback responses for reliability.
- **Tool-Driven Agents**: Dedicated calculator tool for precise YoY growth calculations, preventing LLM math hallucinations.
- **Extensible Architecture**: Easily add new agents, tools, or data sources.
- **Production-Grade Error Handling**: Tenacity retries, fallback nodes, and clear API error messaging.
- **Debuggability**: Explicit query propagation and context logging for troubleshooting.

---

## Tech Stack & Tools

- **FastAPI**: REST API server
- **LangChain + LangGraph**: Agentic workflow orchestration
- **ChromaDB**: Vector database for semantic chunk retrieval
- **HuggingFace InferenceClient**: mistralai/Mistral-7B-Instruct-v0.2 for reasoning and response generation
- **HuggingFace Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` for semantic search
- **Tenacity**: Robust retries and error handling
- **Python**: Core language

---

## How to Run

### 1. Setup Environment
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# Or
source venv/bin/activate  # On macOS/Linux
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure API Keys
Edit `.env` and add your HuggingFace token:
```env
HF_TOKEN="your_huggingface_token_here"
```

### 4. Prepare Data
Download SEC 10-K PDF reports (e.g., Apple, Microsoft, Google for 2023-2025) and place them in the `data/` folder.

### 5. Run Ingestion (One-time)
```bash
cd backend/app/engine
python ingest.py
```
This creates the `chroma_db/` folder with indexed semantic chunks.

### 6. Start API Server
```bash
cd ../../../
uvicorn backend.app.main:app --reload --port 8000
```

### 7. Test the Agent
```bash
curl -X POST "http://127.0.0.1:8000/api/chat" \
-H "Content-Type: application/json" \
-d '{"message": "What was Apple's revenue in 2025, and what is the YoY growth compared to 2024?"}'
```
Or use the health check:
```bash
curl http://127.0.0.1:8000/health
```

---

## Sample Test Questions
1.	What was Microsoft's total revenue in 2024?
2.	What was Microsoft's total revenue in 2025?
3.	Compare Microsoft's revenue in 2024 vs 2025?
4.	What are the main risk factors mentioned in Microsoft's 2025 SEC 10-K?
5.	Calculate Microsoft’s YoY growth from 2024 to 2025?
6.	Summarize the competitive advantages Microsoft highlights in its 2024 v/s 2025 filing.

---

## Project Structure
```
/delaware-assignment
├── backend/
│   └── app/
│       ├── __init__.py
│       ├── main.py                 # FastAPI entry point
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── graph.py            # LangGraph orchestration
│       ├── engine/
│       │   ├── __init__.py
│       │   ├── ingest.py           # Semantic chunking
│       │   ├── rag.py              # Query engine + retries
│       └── tools/
│           ├── __init__.py
│           ├── calculator.py       # YoY growth calculation
├── chroma_db/                      # Vector DB storage
│   ├── chroma.sqlite3
│   └── ...
├── data/                           # Place PDF reports here
├── .env                            # API key configuration
├── requirements.txt                # Python dependencies
├── ADR.md                          # Architectural Decision Record
├── test_evaluation_MSFT_2025.py    # Test scripts for one of the document
├── test_evaluation_suite.py        # Test suite
├── vector_db_analysis.ipynb        # Analysis notebook for vector DB 
└── __pycache__/                    # Python cache files
```

---

## Extensibility

This system is designed for easy extension. To add new agents, tools, or data sources:

- **Agents**: Add a new Python file in `backend/app/agents/` and register it in `main.py` or `graph.py`.
- **Tools**: Add your tool in `backend/app/tools/` and import it where needed.
- **Data Sources**: Integrate new sources in `backend/app/engine/` and update ingestion logic.

See code comments and existing agent/tool files for examples.

---

## Troubleshooting

**ImportError: No module named 'chromadb'**
```bash
pip install -r requirements.txt
```

**"Cannot locate ChromaDB" error**
- Make sure you ran `ingest.py` first
- Check that `chroma_db/` folder was created in project root

**API returns 503**
- Check your `HF_TOKEN` in `.env`
- Verify internet connection
- Check HuggingFace API quota limits

---

**Built with:** FastAPI • LangChain • LangGraph • ChromaDB • HuggingFace InferenceClient

---

## License & Contribution

This project is open source. Contributions are welcome!

- Fork the repository, create a feature branch, and submit a pull request.
- For major changes, please open an issue first to discuss what you would like to change.
- By contributing, you agree to license your work under the same open source terms as this project.
