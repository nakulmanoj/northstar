# NorthStar — Enterprise GenAI Knowledge Assistant

NorthStar is an enterprise-grade Retrieval-Augmented Generation (RAG) system with multi-format ingestion, an embedding-based vector repository, hybrid retrieval, citation grounding, prompt optimization, guardrails, automated evaluation, and observability.

---

## 🌟 Architecture & Key Capabilities

- **Multi-Format Ingestion**: Unstructured & structured document parsing (`PDF`, `DOCX`, `HTML`, `TXT`, `CSV`, `JSON`, `Markdown`) via PyMuPDF and Unstructured.
- **Semantic & Recursive Chunking**: Configurable chunk size and overlap with full metadata propagation (source, page, section, doc_id).
- **Knowledge Repository**: ChromaDB vector store with cosine similarity, Gemini `text-embedding-004` (768-dim) with task-type hints (`RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY`), and an offline deterministic fallback.
- **Hybrid Retrieval**: Combines dense vector similarity with sparse BM25 lexical search using **Reciprocal Rank Fusion (RRF)** ($k=60$) and cross-encoder re-ranking.
- **Citation Grounding**: Automated inline source attribution (`[1]`, `[2]`), claim-to-chunk provenance mapping, ungrounded claim flagging, and orphan citation removal.
- **Enterprise Guardrails**:
  - **Input Guard**: PII detection and redaction (emails, phone numbers, SSNs, credit cards, IP addresses), prompt injection & jailbreak heuristics, topic fencing.
  - **Output Guard**: Hallucination scoring, secret/credential leakage masking, and content toxicity filters.
- **Prompt Engineering**: Versioned Jinja2 prompt templates (`system.j2`, `rag_answer.j2`, `query_rewrite.j2`) managed by `PromptManager`.
- **Automated Evaluation**: Automated test suite measuring Faithfulness, Answer Relevancy, Context Precision, Context Recall, and Citation Accuracy against golden QA datasets (`scripts/run_eval.py`).
- **Observability**: OpenTelemetry-ready telemetry with execution spans, structured logging (`structlog`), correlation IDs, latency tracking, and token accounting.
- **Serving & Frontend**:
  - **FastAPI**: REST API with `/chat`, `/chat/stream` (SSE), `/search`, `/ingest`, and `/health`.
  - **Streamlit**: Interactive enterprise UI with conversation memory, expandable citation cards, and drag-and-drop document ingestion.

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.12+
- (Optional) Google AI Studio API key for live Gemini 2.5 Flash calls → [aistudio.google.com](https://aistudio.google.com) *(System automatically runs in offline/mock mode if no key is provided)*

### 2. Installation
```powershell
# Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# Install package with dependencies
pip install -e ".[dev]"
pip install streamlit
```

### 3. Configuration
Copy the template and configure your environment:
```powershell
copy .env.example .env
```
Edit `.env` and set `GOOGLE_API_KEY=your_key` if using live Gemini.

---

## 🖥️ Running the Application

### Option A: Streamlit UI
Launch the interactive enterprise chat application:
```powershell
streamlit run app/main.py
```
Open **http://localhost:8501** in your browser to chat, view grounded citations, and upload documents.

### Option B: FastAPI Backend
Start the REST API server:
```powershell
uvicorn northstar.api.main:app --reload --port 8000
```
Interactive OpenAPI documentation is available at **http://localhost:8000/docs**.

---

## 📊 Automated Evaluation Suite

Run the built-in evaluation runner against the golden QA dataset:
```powershell
python scripts/run_eval.py
```

Target evaluation metrics:
| Metric | Benchmark | Description |
|---|---|---|
| **Faithfulness** | ≥ 85% | Factual grounding in retrieved source context |
| **Answer Relevancy** | ≥ 80% | Direct address of query objectives |
| **Context Precision** | ≥ 75% | Relevant chunks among retrieved candidates |
| **Context Recall** | ≥ 70% | Ground truth coverage in retrieved context |
| **Citation Accuracy** | ≥ 90% | Validity and precision of source citations |
| **Latency** | ≤ 3000 ms | End-to-end request turnaround |

---

## 🧪 Running Tests

Execute the automated test suite with pytest:
```powershell
pytest tests/ -v
```

---

## 🐳 Docker Deployment

Run the complete multi-container stack (API + Streamlit UI):
```bash
docker compose up --build
```
- API: `http://localhost:8000`
- Web UI: `http://localhost:8501`
