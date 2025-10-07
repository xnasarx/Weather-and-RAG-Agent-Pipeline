# Weather + RAG Agent

A clean demonstration of **LangGraph** for agent orchestration, **LangChain** for LLM/embeddings/vector operations, and **LangSmith** for tracing and evaluation. The agent intelligently routes between real-time weather fetching and document-based RAG (Retrieval-Augmented Generation).

## Features

- **Real-time Weather**: Fetch current weather via OpenWeatherMap API
- **Document RAG**: Answer questions from local PDFs using vector search
- **Intelligent Routing**: LangGraph automatically decides which tool to use
- **Streamlit UI**: Clean chat interface with source citations
- **LangSmith Integration**: Full tracing and evaluation metrics

## Tech Stack

- **LLM**: Mistral-7B-Instruct-v0.3 via Hugging Face Inference
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Vector Database**: Qdrant (local Docker container)
- **Framework**: LangGraph + LangChain split packages
- **UI**: Streamlit

## Project Structure

```
.
├── app.py                    # Streamlit chat interface
├── agent_graph.py            # LangGraph routing logic
├── rag_handler.py            # PDF processing, embeddings, RAG pipeline
├── weather.py                # Weather API integration
├── tests/                    # Test suite
├── docs/
│   ├── logs/                 # JSON run logs
│   └── graph.png             # Visual graph representation
├── .env.example              # Environment template
├── requirements.txt
└── README.md
```

## Prerequisites

- **Windows 10/11** with VS Code
- **Python 3.10+**
- **Docker Desktop** (for Qdrant)
- **OpenWeatherMap API Key** ([Get one here](https://openweathermap.org/api))
- **Hugging Face Account** with access token
- **LangSmith Account** with API key (free tier works)
- A local PDF file for RAG testing

## Quick Start

### 1. Clone and Setup Environment

```powershell
cd "D:\AI Agent using LangGraph"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` with your credentials:

```ini
# API Keys
OWM_API_KEY=your_openweathermap_key
HF_TOKEN=your_huggingface_token
LANGSMITH_API_KEY=your_langsmith_key

# Models
HF_LLM_MODEL=mistralai/Mistral-7B-Instruct-v0.3
HF_LLM_FALLBACK_MODEL=HuggingFaceH4/zephyr-7b-beta
HF_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
USE_HF_INFERENCE=True

# Qdrant Configuration
QDRANT_HOST=127.0.0.1
QDRANT_PORT=6333
QDRANT_COLLECTION=demo_pdf

# Data
PDF_PATH=D:\demo.pdf

# LangSmith Tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_PROJECT=ai-pipeline-demo
```

### 3. Start Qdrant Vector Database

**First time setup:**

```powershell
docker run --name qdrant-local -p 6333:6333 -v "D:\AI Agent using LangGraph\qdrant_storage:/qdrant/storage" qdrant/qdrant:latest
```

**Subsequent starts:**

```powershell
docker start qdrant-local
```

Verify at: http://127.0.0.1:6333

### 4. Launch the Application

```powershell
streamlit run app.py
```

Open browser at: http://localhost:8501

## Usage

### Initial Setup

1. Click **"Build / Refresh Qdrant from PDF"** in the sidebar to index your PDF
2. Select an operation mode:
   - **auto**: Agent decides which tool to use
   - **weather**: Weather queries only
   - **rag**: Document questions only

### Example Queries

**Weather:**
```
weather in Toronto
What's the temperature in London?
```

**Document RAG:**
```
What does the document say about cheese?
Summarize the main points from page 3
```

### Source Citations

RAG answers include page references (e.g., "Sources: p3, p4") for transparency and verification.

## Architecture

### LangGraph Flow

```
User Query → Router → Decision
                ├─→ Weather Tool (OpenWeatherMap)
                └─→ RAG Pipeline (Qdrant + LLM)
```

### RAG Pipeline

1. **Ingestion**: PDF → chunked via RecursiveCharacterTextSplitter
2. **Embedding**: Text chunks → vectors (all-MiniLM-L6-v2)
3. **Storage**: Vectors stored in local Qdrant
4. **Retrieval**: Similarity search for relevant chunks
5. **Generation**: LLM generates answer with sources
6. **Tracing**: LangSmith logs + feedback metrics

## Testing

Run the test suite:

```powershell
docker start qdrant-local
.\.venv\Scripts\Activate.ps1
pytest -q
```

**Test Coverage:**
- Weather API mocking and parsing
- Embedding model loading
- Vector retrieval from Qdrant
- End-to-end RAG processing

## LangSmith Monitoring

View traces at: https://smith.langchain.com

### LangSmith Run Tree
![LangSmith run tree](docs/rag_answer.png)

**Local Logs:**
```
docs/logs/rag_runs.jsonl
docs/logs/weather_runs.jsonl
docs/logs/rag_ingest_runs.jsonl
```

## Optional: Graph Visualization

### Install Graphviz

```powershell
winget install -e --id Graphviz.Graphviz
```

Verify installation (in new terminal):

```powershell
dot -V
```

### Install Python Bindings

```powershell
.\.venv\Scripts\Activate.ps1
pip install graphviz pydot
```

Restart the app to generate `docs/graph.png`

### Architecture Graph
![LangGraph topology](docs/graph.png)

## Troubleshooting

### Qdrant Connection Issues

**Problem:** "WinError 10061" or connection refused

**Solution:**
```powershell
docker ps                      # Check if running
docker logs -f qdrant-local    # View logs
```

If port conflict:
```powershell
docker run --name qdrant-local -p 6334:6333 -v "D:\AI Agent using LangGraph\qdrant_storage:/qdrant/storage" qdrant/qdrant:latest
```
Update `.env`: `QDRANT_PORT=6334`

### Docker Container Name Conflict

```powershell
docker rm -f qdrant-local
docker run --name qdrant-local -p 6333:6333 -v "D:\AI Agent using LangGraph\qdrant_storage:/qdrant/storage" qdrant/qdrant:latest
```

### Hugging Face Authentication

**Problem:** 401/403/404 errors

**Solutions:**
1. Verify `HF_TOKEN` is set correctly
2. Accept model license at Hugging Face if gated
3. Try fallback model in `.env`:
   ```ini
   HF_LLM_FALLBACK_MODEL=HuggingFaceH4/zephyr-7b-beta
   ```

### Environment Variables Not Loading

Restart terminal/VS Code or set explicitly:

```powershell
$env:HF_LLM_MODEL="mistralai/Mistral-7B-Instruct-v0.3"
```

### Graphviz "dot not recognized"

1. Verify installation: `dot -V` in new terminal
2. Add to PATH: `C:\Program Files\Graphviz\bin`
3. Restart VS Code
4. Install Python packages: `pip install graphviz pydot`

## Contributing

Contributions welcome! Please ensure:

- Code remains interview-friendly (clear, concise)
- Use LangChain split packages (`langchain-huggingface`, `langchain-qdrant`)
- Add/update tests for core functionality
- Never commit secrets (keep `.env` local, update `.env.example`)

### Recommended .gitignore

```
.venv/
__pycache__/
*.pyc
.streamlit/
.cache/
huggingface/
docs/logs/*
!docs/logs/.gitkeep
qdrant_storage/
.vscode/
.env
```

## License

MIT License - Free to use, copy, modify, and distribute with attribution.

## Credits

- **LangGraph**: Agent orchestration framework
- **LangChain**: LLM and vector store abstractions
- **LangSmith**: Tracing and evaluation platform
- **Qdrant**: Vector database
- **Hugging Face**: Models and inference API
- **Streamlit**: Web interface framework

---

**Questions or Issues?** Open an issue or submit a PR on GitHub.