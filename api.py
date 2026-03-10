"""
api.py — FastAPI Backend for Hybrid RAG UI
==========================================
Connects the React frontend to your real Python RAG pipeline.

Run:
    pip install fastapi uvicorn python-multipart
    uvicorn api:app --reload --port 8000

Then open your React UI — it will call http://localhost:8000
"""

import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Make sure project files are importable ──
sys.path.insert(0, os.path.dirname(__file__))

from hybrid_rag import HybridRAGPipeline
from document_loader import DocumentLoader

# ─────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────

app = FastAPI(
    title="Hybrid RAG API",
    description="Domain-Specific Knowledge Retrieval using Hybrid RAG Architecture",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],         # React dev server
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# GLOBAL PIPELINE STATE
# ─────────────────────────────────────────────

pipeline: Optional[HybridRAGPipeline] = None
loader = DocumentLoader()
DOCS_FOLDER = Path(__file__).parent / "documents"
DOCS_FOLDER.mkdir(exist_ok=True)

query_history = []
total_queries = 0

# ─────────────────────────────────────────────
# PYDANTIC MODELS
# ─────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[str]
    retrieved_chunks: List[dict]
    dense_results: List[dict]
    sparse_results: List[dict]
    hybrid_results: List[dict]
    stage_metrics: List[dict]
    eval_metrics: Optional[dict]
    dataset_info: dict
    total_ms: float

class StatusResponse(BaseModel):
    indexed: bool
    num_chunks: int
    num_documents: int
    documents: List[str]
    embedding_model: str
    faiss_type: str
    chunk_size: int
    chunk_overlap: int

# ─────────────────────────────────────────────
# STARTUP — Auto-load documents folder
# ─────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    global pipeline
    pipeline = HybridRAGPipeline()

    docs = loader.load_folder(str(DOCS_FOLDER))
    if docs:
        pipeline.ingest(docs)
        print(f"[API] Auto-loaded {len(docs)} documents from ./documents/")
    else:
        print("[API] No documents in ./documents/ — waiting for upload.")


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.get("/status", response_model=StatusResponse)
def get_status():
    """Returns pipeline status and dataset information."""
    import config
    docs_in_folder = [f.name for f in DOCS_FOLDER.iterdir()
                      if f.suffix.lower() in {".pdf", ".txt", ".docx", ".md"}]
    return StatusResponse(
        indexed        = pipeline._indexed,
        num_chunks     = len(pipeline._chunks),
        num_documents  = len(set(c.metadata.get("parent_doc", "") for c in pipeline._chunks)) if pipeline._chunks else 0,
        documents      = docs_in_folder,
        embedding_model= config.EMBEDDING_MODEL,
        faiss_type     = config.FAISS_INDEX_TYPE,
        chunk_size     = config.CHUNK_SIZE,
        chunk_overlap  = config.CHUNK_OVERLAP,
    )


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF/TXT/DOCX document and re-index the pipeline."""
    global pipeline

    ext = Path(file.filename).suffix.lower()
    if ext not in {".pdf", ".txt", ".docx", ".md"}:
        raise HTTPException(400, f"Unsupported file type: {ext}. Use PDF, TXT, DOCX, or MD.")

    dest = DOCS_FOLDER / file.filename
    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)

    # Re-index all documents
    docs = loader.load_folder(str(DOCS_FOLDER))
    pipeline = HybridRAGPipeline()
    pipeline.ingest(docs)

    return {
        "status": "ok",
        "filename": file.filename,
        "total_docs": len(docs),
        "total_chunks": len(pipeline._chunks)
    }


@app.post("/query", response_model=QueryResponse)
def run_query(req: QueryRequest):
    """Main query endpoint — runs full Hybrid RAG pipeline with relevance guard."""
    global total_queries, query_history

    if not pipeline or not pipeline._indexed:
        raise HTTPException(503, "Pipeline not ready. Upload documents first.")

    raw_query = req.query.strip()
    if not raw_query:
        raise HTTPException(400, "Query cannot be empty.")

    import config

    t0 = time.perf_counter()

    # ── FIX: Use pipeline.query() so the relevance guard always runs ──
    # pipeline.query() normalizes text, spell-corrects, retrieves, reranks,
    # checks the threshold, and returns "not found" if irrelevant.
    rag_response = pipeline.query(
        user_query=raw_query,
        relevant_ids=None,
        show_comparison=False
    )

    total_ms = (time.perf_counter() - t0) * 1000
    total_queries += 1
    query_history.append({"query": raw_query, "total_ms": round(total_ms, 2)})

    # ── Also run individual retrievers for comparison display ──
    # Use the normalized query (same as pipeline used internally)
    import re
    from hybrid_rag import normalize_text
    normalized_q = " ".join(normalize_text(re.sub(r"[^a-z0-9\s]", "", raw_query.lower())))

    dense_raw  = pipeline.dense.retrieve(normalized_q,  config.TOP_K_RETRIEVE)
    sparse_raw = pipeline.sparse.retrieve(normalized_q, config.TOP_K_RETRIEVE)
    hybrid_raw = pipeline.fusion.fuse(dense_raw, sparse_raw, config.TOP_K_RETRIEVE)

    def normalize_results(results):
        if not results: return []
        max_sc = max(sc for _, sc in results) or 1.0
        return [{
            "doc_id":     doc.doc_id,
            "content":    doc.content[:400],
            "source":     doc.source,
            "score":      round(float(sc), 5),
            "norm_score": round(float(sc) / max_sc, 4),
            "parent_doc": doc.metadata.get("parent_doc", doc.doc_id),
        } for doc, sc in results]

    # ── Eval metrics ──
    evaluator = pipeline.comparator.evaluator
    top_ids = [c.doc_id for c in rag_response.retrieved_chunks] if rag_response.retrieved_chunks else []
    k = config.EVAL_K

    def eval_retriever(results):
        ids = [doc.doc_id for doc, _ in results]
        return {
            f"precision_{k}": round(evaluator.precision_at_k(ids, top_ids, k), 4),
            f"recall_{k}":    round(evaluator.recall_at_k(ids, top_ids, k), 4),
            f"f1_{k}":        round(evaluator.f1_at_k(ids, top_ids, k), 4),
            f"ndcg_{k}":      round(evaluator.ndcg_at_k(ids, top_ids, k), 4),
            "mrr":            round(evaluator.mrr(ids, top_ids), 4),
            f"hit_rate_{k}":  round(evaluator.hit_rate_at_k(ids, top_ids, k), 4),
        }

    eval_metrics = {
        "dense":  eval_retriever(dense_raw),
        "sparse": eval_retriever(sparse_raw),
        "hybrid": eval_retriever(hybrid_raw),
        "k": k
    }

    # ── Stage metrics from pipeline response ──
    stage_metrics = [
        {"stage": m.stage, "latency_ms": m.latency_ms, "memory_mb": m.memory_mb}
        for m in rag_response.stage_metrics
    ] if rag_response.stage_metrics else []

    dataset_info = {
        "total_chunks":    len(pipeline._chunks),
        "total_documents": len(set(c.metadata.get("parent_doc", "") for c in pipeline._chunks)),
        "embedding_model": config.EMBEDDING_MODEL,
        "faiss_type":      "IndexFlatIP" if config.FAISS_INDEX_TYPE == "flat" else "IndexIVFFlat",
        "chunk_size":      config.CHUNK_SIZE,
        "chunk_overlap":   config.CHUNK_OVERLAP,
        "bm25":            "BM25Okapi" if pipeline.sparse._has_bm25 else "TF fallback",
        "llm_provider":    config.LLM_PROVIDER,
    }

    return QueryResponse(
        query            = raw_query,
        answer           = rag_response.answer,
        sources          = rag_response.sources,
        retrieved_chunks = [
            {"doc_id": c.doc_id, "content": c.content[:500],
             "source": c.source, "score": round(c.score, 5)}
            for c in rag_response.retrieved_chunks
        ],
        dense_results    = normalize_results(dense_raw),
        sparse_results   = normalize_results(sparse_raw),
        hybrid_results   = normalize_results(hybrid_raw),
        stage_metrics    = stage_metrics,
        eval_metrics     = eval_metrics,
        dataset_info     = dataset_info,
        total_ms         = round(total_ms, 2),
    )


@app.get("/history")
def get_history():
    return {"history": query_history[-20:], "total": total_queries}


@app.get("/")
def root():
    return {"message": "Hybrid RAG API is running. POST /query to search."}