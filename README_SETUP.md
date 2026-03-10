# HybridRAG — Domain-Specific Knowledge Retrieval System
## Major Project — Complete Setup Guide

---

## Project Architecture

```
React UI (HybridRAGUI.jsx)
        ↓  HTTP POST /query
FastAPI Backend (api.py)
        ↓
HybridRAGPipeline (hybrid_rag.py)
        ↓              ↓
FAISS Dense         BM25 Sparse
(sentence-transformers)  (rank-bm25)
        ↓              ↓
      RRF Fusion (Reciprocal Rank Fusion)
              ↓
       CrossEncoder Reranking
              ↓
        LLM Generation
              ↓
     JSON Response → React UI
```

---

## Folder Structure

```
HybridRAG/
├── api.py                ← FastAPI backend (NEW — connects UI to pipeline)
├── hybrid_rag.py         ← Core RAG engine
├── config.py             ← All configuration
├── document_loader.py    ← Load PDFs/TXTs
├── sample_data.py        ← Sample test data
├── evaluator.py          ← Evaluation metrics
├── main.py               ← CLI interface
├── HybridRAGUI.jsx       ← React UI (NEW — professional frontend)
├── requirements.txt      ← Python dependencies
└── documents/            ← PUT YOUR PDFs HERE
    └── NCERT-Class-11-Biology.pdf
```

---

## Step 1 — Install Python dependencies

```bash
pip install fastapi uvicorn python-multipart
pip install numpy sentence-transformers faiss-cpu rank-bm25
pip install PyPDF2 python-docx openai
# Already installed from before:
# spellchecker nltk
```

---

## Step 2 — Put documents in /documents folder

```bash
# Your NCERT PDF is already there
# Add more PDFs as needed:
cp your_document.pdf documents/
```

---

## Step 3 — Start the FastAPI backend

```bash
cd HybridRAG
uvicorn api:app --reload --port 8000
```

You will see:
```
[API] Auto-loaded 1 documents from ./documents/
[Chunker] 42 chunks from 1 documents
[DenseRetriever] ✔ FAISS index built: 42 vectors
INFO: Uvicorn running on http://127.0.0.1:8000
```

---

## Step 4 — Open the React UI

**Option A — Use directly in Claude (already rendered)**

**Option B — Run locally with React:**
```bash
npx create-react-app rag-ui
cd rag-ui
cp ../HybridRAGUI.jsx src/App.jsx
npm start
```

**Option C — Embed in a single HTML file:**
Use the JSX artifact directly in your browser via Claude.

---

## API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `GET /status` | GET | Pipeline status, document info |
| `POST /query` | POST | Run hybrid RAG query |
| `POST /upload` | POST | Upload new PDF and re-index |
| `GET /history` | GET | Last 20 queries |

### Example query:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain photosynthesis"}'
```

---

## UI Features

| Tab | Content |
|---|---|
| Retrieval Evidence | Dense vs Sparse vs Hybrid score bars |
| Retriever Comparison | Expandable chunk cards, top 5 per retriever |
| Eval Metrics | Precision@K, Recall@K, F1, NDCG, MRR gauges + table |
| Performance | Real latency per stage, throughput |
| Dataset Info | Chunks, documents, model info |

---

## Connect OpenAI for Real Answers

In `config.py`:
```python
LLM_PROVIDER = "openai"
OPENAI_API_KEY = "sk-your-key-here"
```

---

## Demo Queries (for presentation)

```
What is photosynthesis?
Explain the cell theory
Describe the stages of mitosis
What is the role of chlorophyll?
Explain DNA replication
What are prokaryotic and eukaryotic cells?
```
