"""
hybrid_rag.py — Complete Hybrid RAG Core Engine
================================================
Components:
  DocumentChunker   → splits docs into overlapping chunks
  DenseRetriever    → FAISS real vector index (sentence-transformers)
  SparseRetriever   → BM25Okapi keyword index
  RecipRankFusion   → merges dense + sparse results
  Reranker          → CrossEncoder re-scoring
  LLMGenerator      → OpenAI / HuggingFace / Mock
  RAGEvaluator      → Precision@K, Recall@K, F1@K, NDCG@K, MRR, HitRate@K
  ComparisonEngine  → Dense vs Sparse vs Hybrid side-by-side table
  PerformanceTracker→ per-stage latency + memory + throughput
  HybridRAGPipeline → orchestrates everything
"""

import os
import time
import tracemalloc
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import config
import re
from spellchecker import SpellChecker

from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

def normalize_text(text: str):
    words = re.findall(r'\b[a-z]+\b', text.lower())
    return [lemmatizer.lemmatize(w) for w in words]

# ═══════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════

@dataclass
class Document:
    doc_id:   str
    content:  str
    source:   str
    metadata: Dict = field(default_factory=dict)

@dataclass
class RetrievedChunk:
    doc_id:         str
    content:        str
    source:         str
    score:          float
    retrieval_type: str   # 'dense' | 'sparse' | 'hybrid'

@dataclass
class StageMetric:
    stage:      str
    latency_ms: float
    memory_mb:  float

@dataclass
class EvalMetrics:
    retriever:    str
    precision_k:  float
    recall_k:     float
    f1_k:         float
    ndcg_k:       float
    mrr:          float
    hit_rate_k:   float
    k:            int

@dataclass
class RAGResponse:
    query:            str
    answer:           str
    retrieved_chunks: List[RetrievedChunk]
    sources:          List[str]
    stage_metrics:    List[StageMetric]       = field(default_factory=list)
    eval_metrics:     Optional[Dict]          = None


# ═══════════════════════════════════════════
# STAGE TIMER
# ═══════════════════════════════════════════

class StageTimer:
    """Context manager — measures wall-clock latency and peak memory."""

    def __init__(self, name: str):
        self.name       = name
        self.latency_ms = 0.0
        self.memory_mb  = 0.0

    def __enter__(self):
        tracemalloc.start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.latency_ms = (time.perf_counter() - self._t0) * 1000
        _, peak = tracemalloc.get_traced_memory()
        self.memory_mb = peak / 1024 / 1024
        tracemalloc.stop()

    @property
    def metric(self) -> StageMetric:
        return StageMetric(self.name, round(self.latency_ms, 2), round(self.memory_mb, 4))


# ═══════════════════════════════════════════
# 1. DOCUMENT CHUNKER
# ═══════════════════════════════════════════

class DocumentChunker:
    """
    Splits raw documents into overlapping word-based chunks.
    Overlap prevents important context from being cut at boundaries.
    """

    def __init__(self, chunk_size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.overlap    = overlap

    def chunk_text(self, text: str, doc_id: str, source: str) -> List[Document]:
        words  = text.split()
        chunks = []
        start  = 0
        idx    = 0
        while start < len(words):
            end        = min(start + self.chunk_size, len(words))
            chunk_text = " ".join(words[start:end])
            chunks.append(Document(
                doc_id   = f"{doc_id}_chunk_{idx}",
                content  = chunk_text,
                source   = source,
                metadata = {"chunk_index": idx, "parent_doc": doc_id,
                            "word_start": start, "word_end": end}
            ))
            start += self.chunk_size - self.overlap
            idx   += 1
        return chunks

    def chunk_documents(self, documents: List[Dict]) -> List[Document]:
        all_chunks = []
        for doc in documents:
            chunks = self.chunk_text(
                text   = doc["content"],
                doc_id = doc["id"],
                source = doc.get("source", "unknown")
            )
            all_chunks.extend(chunks)
        if config.VERBOSE:
            print(f"[Chunker] {len(all_chunks)} chunks from {len(documents)} documents "
                  f"(size={self.chunk_size}, overlap={self.overlap})")
        return all_chunks


# ═══════════════════════════════════════════
# 2. DENSE RETRIEVER — REAL FAISS
# ═══════════════════════════════════════════

class DenseRetriever:
    """
    Encodes documents with sentence-transformers and indexes with FAISS.

    Index types (set in config.py):
      "flat" → IndexFlatIP  — exact search, best accuracy, slower for >1M docs
      "ivf"  → IndexIVFFlat — approximate search, much faster for large corpora
    """

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        self.model_name = model_name
        self.documents: List[Document] = []
        self.index      = None
        self.dim        = 384
        self._load_model()
        self._load_faiss()

    def _load_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.model          = SentenceTransformer(self.model_name)
            self.use_real_model = True
            if config.VERBOSE:
                print(f"[DenseRetriever] ✔ SentenceTransformer: {self.model_name}")
        except ImportError:
            self.model          = None
            self.use_real_model = False
            if config.VERBOSE:
                print("[DenseRetriever] ⚠ sentence-transformers not found → mock embeddings")

    def _load_faiss(self):
        try:
            import faiss as _faiss
            self._faiss     = _faiss
            self.use_faiss  = True
            if config.VERBOSE:
                print(f"[DenseRetriever] ✔ FAISS loaded (index_type={config.FAISS_INDEX_TYPE})")
        except ImportError:
            self._faiss    = None
            self.use_faiss = False
            if config.VERBOSE:
                print("[DenseRetriever] ⚠ faiss-cpu not found → numpy cosine similarity")

    def _encode(self, texts: List[str]) -> np.ndarray:
        if self.use_real_model:
            vecs = self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            return vecs.astype("float32")
        # Deterministic mock: hash-seeded random unit vectors
        result = []
        for t in texts:
            np.random.seed(abs(hash(t[:50])) % (2 ** 31))
            v = np.random.randn(self.dim).astype("float32")
            result.append(v / (np.linalg.norm(v) + 1e-10))
        return np.vstack(result)

    def _build_faiss_index(self, embeddings: np.ndarray):
        faiss = self._faiss
        n, d  = embeddings.shape

        if config.FAISS_INDEX_TYPE == "ivf" and n > config.FAISS_NLIST:
            # IVF index: faster for large corpora
            quantizer  = faiss.IndexFlatIP(d)
            self.index = faiss.IndexIVFFlat(quantizer, d, config.FAISS_NLIST,
                                            faiss.METRIC_INNER_PRODUCT)
            self.index.train(embeddings)
        else:
            # Flat exact index (best for small/medium corpora)
            self.index = faiss.IndexFlatIP(d)

        self.index.add(embeddings)
        if config.VERBOSE:
            print(f"[DenseRetriever] ✔ FAISS index built: "
                  f"{self.index.ntotal} vectors, dim={d}, "
                  f"type={'IVF' if config.FAISS_INDEX_TYPE == 'ivf' else 'Flat'}")

    def index_documents(self, documents: List[Document]):
        self.documents = documents
        embeddings     = self._encode([d.content for d in documents])
        self.dim       = embeddings.shape[1]

        if self.use_faiss:
            self._build_faiss_index(embeddings)
        else:
            self._embeddings = embeddings
            if config.VERBOSE:
                print(f"[DenseRetriever] numpy fallback index: {len(documents)} vectors")

    def retrieve(self, query: str, top_k: int = config.TOP_K_RETRIEVE) -> List[Tuple[Document, float]]:
        if not self.documents:
            return []
        query_vec = self._encode([query])

        if self.use_faiss:
            scores, indices = self.index.search(query_vec, min(top_k, len(self.documents)))
            return [
                (self.documents[i], float(scores[0][r]))
                for r, i in enumerate(indices[0])
                if 0 <= i < len(self.documents)
            ]
        else:
            sims    = (self._embeddings @ query_vec.T).flatten()
            top_idx = np.argsort(sims)[::-1][:top_k]
            return [(self.documents[i], float(sims[i])) for i in top_idx]


# ═══════════════════════════════════════════
# 3. SPARSE RETRIEVER — BM25
# ═══════════════════════════════════════════

class SparseRetriever:
    """
    BM25Okapi keyword retrieval.
    Excellent for exact term matching — complements dense retrieval.
    Falls back to TF scoring if rank_bm25 not installed.
    """

    def __init__(self):
        self.documents:  List[Document] = []
        self.bm25        = None
        self._has_bm25   = False
        self._tf_index   = []
        self._doc_lengths= []

    def _tokenize(self, text: str) -> List[str]:
        return normalize_text(text)

    def index_documents(self, documents: List[Document]):
        self.documents = documents
        tokenized      = [self._tokenize(d.content) for d in documents]
        try:
            from rank_bm25 import BM25Okapi
            self.bm25      = BM25Okapi(tokenized)
            self._has_bm25 = True
            if config.VERBOSE:
                print(f"[SparseRetriever] ✔ BM25Okapi index: {len(documents)} docs")
        except ImportError:
            from collections import Counter
            self._tf_index    = [Counter(t) for t in tokenized]
            self._doc_lengths = [max(len(t), 1) for t in tokenized]
            if config.VERBOSE:
                print("[SparseRetriever] ⚠ rank_bm25 not found → TF fallback")

    def retrieve(self, query: str, top_k: int = config.TOP_K_RETRIEVE) -> List[Tuple[Document, float]]:
        if not self.documents:
            return []
        tokens = self._tokenize(query)
        if self._has_bm25:
            scores = np.array(self.bm25.get_scores(tokens))
        else:
            scores = np.array([
                sum(self._tf_index[i].get(t, 0) / self._doc_lengths[i] for t in tokens)
                for i in range(len(self.documents))
            ])
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.documents[i], float(scores[i])) for i in top_idx]


# ═══════════════════════════════════════════
# 4. RECIPROCAL RANK FUSION
# ═══════════════════════════════════════════

class RecipRankFusion:
    """
    Merges ranked lists from dense and sparse retrievers.
    Formula: score(d) = Σ 1 / (k + rank_i)

    k=60 is standard — higher k smooths out rank differences.
    """

    def __init__(self, k: int = config.RRF_K):
        self.k = k

    def fuse(
        self,
        dense_results:  List[Tuple[Document, float]],
        sparse_results: List[Tuple[Document, float]],
        top_k: int = config.TOP_K_RETRIEVE
    ) -> List[Tuple[Document, float]]:

        scores:  Dict[str, float]    = {}
        doc_map: Dict[str, Document] = {}

        for rank, (doc, _) in enumerate(dense_results):
            scores[doc.doc_id]  = scores.get(doc.doc_id, 0) + 1 / (self.k + rank + 1)
            doc_map[doc.doc_id] = doc

        for rank, (doc, _) in enumerate(sparse_results):
            scores[doc.doc_id]  = scores.get(doc.doc_id, 0) + 1 / (self.k + rank + 1)
            doc_map[doc.doc_id] = doc

        sorted_ids = sorted(scores, key=scores.__getitem__, reverse=True)[:top_k]
        return [(doc_map[did], scores[did]) for did in sorted_ids]


# ═══════════════════════════════════════════
# 5. RERANKER — CROSS ENCODER
# ═══════════════════════════════════════════

class Reranker:
    """
    CrossEncoder scores (query, passage) pairs jointly.
    Much more accurate than bi-encoder scores, but slower.
    Used only on the small fused candidate set (top_k_retrieve).
    """

    def __init__(self):
        try:
            from sentence_transformers import CrossEncoder
            self.model   = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            self.use_ce  = True
            if config.VERBOSE:
                print("[Reranker] ✔ CrossEncoder: ms-marco-MiniLM-L-6-v2")
        except Exception:
            self.model  = None
            self.use_ce = False
            if config.VERBOSE:
                print("[Reranker] ⚠ CrossEncoder not available → score passthrough")

    def rerank(
        self,
        query:      str,
        candidates: List[Tuple[Document, float]],
        top_k:      int = config.TOP_K_RERANK
    ) -> List[Tuple[Document, float]]:

        if not candidates:
            return []
        if self.use_ce:
            pairs     = [(query, doc.content) for doc, _ in candidates]
            ce_scores = self.model.predict(pairs)
            ranked    = sorted(
                zip([d for d, _ in candidates], ce_scores.tolist()),
                key=lambda x: x[1], reverse=True
            )
            return ranked[:top_k]

        # ── FIX: No CrossEncoder → compute real cosine similarity as fallback ──
        # RRF scores (~0.016-0.032) cannot be used as relevance thresholds.
        # Use token-overlap similarity between query and each chunk instead.
        query_tokens = set(re.findall(r'\b[a-z]{2,}\b', query.lower()))
        scored = []
        for doc, rrf_score in candidates:
            doc_tokens = set(re.findall(r'\b[a-z]{2,}\b', doc.content.lower()))
            if not query_tokens or not doc_tokens:
                sim = 0.0
            else:
                # Jaccard similarity — interpretable, threshold-friendly (0 to 1)
                intersection = len(query_tokens & doc_tokens)
                union = len(query_tokens | doc_tokens)
                sim = intersection / union if union else 0.0
            scored.append((doc, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


# ═══════════════════════════════════════════
# 6. LLM GENERATOR
# ═══════════════════════════════════════════

class LLMGenerator:
    """
    Generates grounded answers from retrieved context.
    Supports: OpenAI GPT | HuggingFace local models | Mock (demo)
    """

    def __init__(
        self,
        provider: str = config.LLM_PROVIDER,
        model:    str = config.LLM_MODEL,
        api_key:  str = config.OPENAI_API_KEY
    ):
        self.provider = provider
        self.model    = model
        self.api_key  = api_key or os.environ.get("OPENAI_API_KEY", "")

    def _build_prompt(self, query: str, chunks: List[RetrievedChunk], mode: str) -> str:

        context = "\n\n".join([
            f"[Source {i+1}: {c.source}]\n{c.content}"
            for i, c in enumerate(chunks)
        ])

        if mode == "one_word":
            instruction = "Answer in ONE WORD only."
        elif mode == "one_sentence":
            instruction = "Answer in ONE sentence only."
        elif mode == "short":
            instruction = "Answer briefly."
        elif mode == "long":
            instruction = """Provide a detailed explanation.
            - Include definitions if needed.
            - Explain the mechanism clearly.
            - Use multiple sentences.
            - Cover all important aspects from the context.
            """
        else:
            instruction = "Answer appropriately based on the question."

        return f"""You are a domain expert assistant.
    {instruction}
    Answer using ONLY the CONTEXT below.

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""

    def generate(self, query: str, chunks: List[RetrievedChunk], mode: str = "auto") -> str:
        prompt = self._build_prompt(query, chunks, mode)
        if self.provider == "openai":
            return self._openai(prompt)
        elif self.provider == "huggingface":
            return self._huggingface(prompt)
        return self._mock(chunks)

    def _openai(self, prompt: str) -> str:
        try:
            import openai
            openai.api_key = self.api_key
            r = openai.chat.completions.create(
                model       = self.model,
                messages    = [{"role": "user", "content": prompt}],
                max_tokens  = config.MAX_TOKENS,
                temperature = config.TEMPERATURE
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            return f"[OpenAI Error] {e}"

    def _huggingface(self, prompt: str) -> str:
        try:
            from transformers import pipeline
            pipe = pipeline("text-generation", model=self.model, max_new_tokens=256)
            out  = pipe(prompt, do_sample=False)[0]["generated_text"]
            return out[len(prompt):].strip()
        except Exception as e:
            return f"[HuggingFace Error] {e}"

    def _mock(self, chunks: List[RetrievedChunk]) -> str:
        if not chunks:
            return "No relevant information found in the knowledge base."
        return (
            f"[MOCK ANSWER — Top source: {chunks[0].source}]\n\n"
            f"{chunks[0].content[:600]}\n\n"
            f"Set llm_provider='openai' in config.py for real answers."
        )


# ═══════════════════════════════════════════
# 7. EVALUATOR — FULL IR METRICS
# ═══════════════════════════════════════════

class RAGEvaluator:
    """
    Complete Information Retrieval evaluation.

    Metrics:
      Precision@K  — of top-K retrieved, fraction that are relevant
      Recall@K     — of all relevant, fraction retrieved in top-K
      F1@K         — harmonic mean of Precision and Recall
      NDCG@K       — rewards relevant docs appearing at higher ranks
      MRR          — 1/rank of first relevant result
      HitRate@K    — 1 if any relevant doc in top-K, else 0
    """

    def precision_at_k(self, retrieved: List[str], relevant: List[str], k: int) -> float:
        hits = sum(1 for r in retrieved[:k] if r in relevant)
        return hits / k if k else 0.0

    def recall_at_k(self, retrieved: List[str], relevant: List[str], k: int) -> float:
        if not relevant: return 0.0
        hits = sum(1 for r in retrieved[:k] if r in relevant)
        return hits / len(relevant)

    def f1_at_k(self, retrieved: List[str], relevant: List[str], k: int) -> float:
        p = self.precision_at_k(retrieved, relevant, k)
        r = self.recall_at_k(retrieved, relevant, k)
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def ndcg_at_k(self, retrieved: List[str], relevant: List[str], k: int) -> float:
        dcg  = sum(1 / np.log2(i + 2) for i, r in enumerate(retrieved[:k]) if r in relevant)
        idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
        return dcg / idcg if idcg else 0.0

    def mrr(self, retrieved: List[str], relevant: List[str]) -> float:
        for rank, r in enumerate(retrieved, 1):
            if r in relevant:
                return 1.0 / rank
        return 0.0

    def hit_rate_at_k(self, retrieved: List[str], relevant: List[str], k: int) -> float:
        return 1.0 if any(r in relevant for r in retrieved[:k]) else 0.0

    def evaluate(
        self,
        name:     str,
        results:  List[Tuple[Document, float]],
        relevant: List[str],
        k:        int = config.EVAL_K
    ) -> EvalMetrics:
        retrieved = [doc.doc_id for doc, _ in results]
        return EvalMetrics(
            retriever   = name,
            precision_k = round(self.precision_at_k(retrieved, relevant, k), 4),
            recall_k    = round(self.recall_at_k(retrieved, relevant, k), 4),
            f1_k        = round(self.f1_at_k(retrieved, relevant, k), 4),
            ndcg_k      = round(self.ndcg_at_k(retrieved, relevant, k), 4),
            mrr         = round(self.mrr(retrieved, relevant), 4),
            hit_rate_k  = round(self.hit_rate_at_k(retrieved, relevant, k), 4),
            k           = k
        )


# ═══════════════════════════════════════════
# 8. COMPARISON ENGINE
# ═══════════════════════════════════════════

class ComparisonEngine:
    """
    Prints side-by-side comparison:
      - Retrieved chunks per retriever
      - Metric table with winner highlighted
    """

    def __init__(self):
        self.evaluator = RAGEvaluator()

    def compare(
        self,
        query:          str,
        dense_results:  List[Tuple[Document, float]],
        sparse_results: List[Tuple[Document, float]],
        hybrid_results: List[Tuple[Document, float]],
        relevant_ids:   List[str] = None,
        k:              int       = config.EVAL_K
    ) -> Optional[Dict]:

        print("\n" + "═" * 90)
        print(f"  COMPARISON — '{query[:70]}'")
        print("═" * 90)

        # ── Retrieved chunks table ──
        W = 32
        print(f"\n  {'Rank':<5} {'DENSE (semantic)':<{W}} {'SPARSE (BM25)':<{W}} {'HYBRID (fused)':<{W}}")
        print("  " + "─" * (5 + W * 3))
        n = max(len(dense_results), len(sparse_results), len(hybrid_results), k)
        for i in range(min(n, k)):
            def fmt(lst, idx):
                if idx >= len(lst): return "—"
                doc, sc = lst[idx]
                label = f"{doc.source[:18]}… ({sc:.3f})"
                return label[:W-1]
            print(f"  {i+1:<5} {fmt(dense_results,i):<{W}} {fmt(sparse_results,i):<{W}} {fmt(hybrid_results,i):<{W}}")

        # ── Metrics table ──
        if not relevant_ids:
            print("\n  (No ground-truth provided — skipping metric comparison)")
            print("═" * 90)
            return None

        dm = self.evaluator.evaluate("Dense",  dense_results,  relevant_ids, k)
        sm = self.evaluator.evaluate("Sparse", sparse_results, relevant_ids, k)
        hm = self.evaluator.evaluate("Hybrid", hybrid_results, relevant_ids, k)

        print(f"\n  {'Metric':<18} {'Dense':>10} {'Sparse':>10} {'Hybrid':>10}  Winner")
        print("  " + "─" * 60)

        fields = [
            (f"Precision@{k}", dm.precision_k, sm.precision_k, hm.precision_k),
            (f"Recall@{k}",    dm.recall_k,    sm.recall_k,    hm.recall_k),
            (f"F1@{k}",        dm.f1_k,        sm.f1_k,        hm.f1_k),
            (f"NDCG@{k}",      dm.ndcg_k,      sm.ndcg_k,      hm.ndcg_k),
            ("MRR",            dm.mrr,         sm.mrr,         hm.mrr),
            (f"HitRate@{k}",   dm.hit_rate_k,  sm.hit_rate_k,  hm.hit_rate_k),
        ]
        for label, dv, sv, hv in fields:
            best_val  = max(dv, sv, hv)
            winner    = ("Dense" if dv == best_val else "Sparse" if sv == best_val else "Hybrid")
            print(f"  {label:<18} {dv:>10.4f} {sv:>10.4f} {hv:>10.4f}  ★ {winner}")

        print("═" * 90)
        return {"dense": dm, "sparse": sm, "hybrid": hm}


# ═══════════════════════════════════════════
# 9. PERFORMANCE TRACKER
# ═══════════════════════════════════════════

class PerformanceTracker:
    """
    Tracks per-query and aggregate pipeline performance.
    Measures: latency, memory, throughput.
    """

    def __init__(self):
        self._history: List[List[StageMetric]] = []

    def record(self, metrics: List[StageMetric]):
        self._history.append(metrics)

    def print_stage_report(self, metrics: List[StageMetric]):
        total_ms  = sum(m.latency_ms for m in metrics)
        total_mem = sum(m.memory_mb  for m in metrics)

        print("\n  ⏱  STAGE PERFORMANCE")
        print(f"  {'Stage':<26} {'Latency':>10}  {'Mem (MB)':>10}  Bar")
        print("  " + "─" * 65)
        for m in metrics:
            bar  = "█" * max(1, int(m.latency_ms / max(total_ms, 0.001) * 25))
            print(f"  {m.stage:<26} {m.latency_ms:>8.2f}ms  {m.memory_mb:>10.4f}  {bar}")
        print("  " + "─" * 65)
        tput = 1000 / total_ms if total_ms > 0 else float("inf")
        print(f"  {'TOTAL':<26} {total_ms:>8.2f}ms  {total_mem:>10.4f}")
        print(f"  Throughput: {tput:.1f} queries/sec\n")

    def print_aggregate(self):
        if not self._history:
            return
        totals = [sum(m.latency_ms for m in h) for h in self._history]
        print("\n" + "═" * 55)
        print("  📊  AGGREGATE PERFORMANCE SUMMARY")
        print("═" * 55)
        print(f"  Queries processed  : {len(totals)}")
        print(f"  Average latency    : {np.mean(totals):.2f} ms")
        print(f"  Median  latency    : {np.median(totals):.2f} ms")
        print(f"  Min latency        : {np.min(totals):.2f} ms")
        print(f"  Max latency        : {np.max(totals):.2f} ms")
        print(f"  Std deviation      : {np.std(totals):.2f} ms")
        print(f"  Avg throughput     : {1000/np.mean(totals):.1f} queries/sec")

        # Per-stage breakdown
        stage_names = [m.stage for m in self._history[0]]
        print(f"\n  Per-stage average latency:")
        for stage in stage_names:
            stage_times = [
                m.latency_ms for h in self._history
                for m in h if m.stage == stage
            ]
            if stage_times:
                print(f"    {stage:<26}: {np.mean(stage_times):.2f} ms avg")
        print("═" * 55)


# ═══════════════════════════════════════════
# 10. HYBRID RAG PIPELINE — MAIN ORCHESTRATOR
# ═══════════════════════════════════════════

class HybridRAGPipeline:

    def __init__(self):
        self.chunker    = DocumentChunker()
        self.dense      = DenseRetriever()
        self.sparse     = SparseRetriever()
        self.fusion     = RecipRankFusion()
        self.reranker   = Reranker()
        self.generator  = LLMGenerator()
        self.comparator = ComparisonEngine()
        self.perf       = PerformanceTracker()
        self.spell      = SpellChecker()
        self._indexed   = False
        self._chunks:   List[Document] = []
        # ----------------------------
    # Detect answer format
    # ----------------------------
    def _detect_answer_mode(self, query: str) -> str:
        q = query.lower()

        if any(phrase in q for phrase in [
            "one word", "1 word", "single word", "in one word"
        ]):
            return "one_word"

        if any(phrase in q for phrase in [
            "one sentence", "1 sentence", "single sentence"
        ]):
            return "one_sentence"

        if q.startswith(("what is", "who is", "define", "name")):
            return "short"

        if any(word in q for word in ["explain", "describe", "elaborate", "why", "how", "discuss","process", "mechanism", "working", "advantages", "effects","importance", "role", "function"]):
            return "long"

        return "auto"
    # ----------------------------
    # Normalize query
    # ----------------------------
    def _normalize_query(self, q: str) -> str:
        q = q.lower()
        q = re.sub(r"[^a-z0-9\s]", "", q)
        return q

    # ----------------------------
    # Correct spelling
    # ----------------------------
    def _correct_spelling(self, q: str) -> str:
        corrected = []
        for word in q.split():
            corrected.append(self.spell.correction(word) or word)
        return " ".join(corrected)

    def ingest(self, documents: List[Dict]):

        print("\n" + "═" * 55)
        print("  INGESTION PHASE")
        print("═" * 55)

        with StageTimer("Chunking") as t:
            self._chunks = self.chunker.chunk_documents(documents)
        print(f"  Chunking          : {t.latency_ms:.1f}ms")

        with StageTimer("FAISS Index Build") as t:
            self.dense.index_documents(self._chunks)
        print(f"  Dense Index       : {t.latency_ms:.1f}ms")

        with StageTimer("BM25 Index Build") as t:
            self.sparse.index_documents(self._chunks)
        print(f"  Sparse Index      : {t.latency_ms:.1f}ms")

        self._indexed = True
        print(f"\n  ✔ Ready — {len(self._chunks)} chunks indexed\n")

    def query(
        self,
        user_query:      str,
        relevant_ids:    List[str] = None,
        show_comparison: bool      = True
    ) -> RAGResponse:

        if not self._indexed:
            raise RuntimeError("Call ingest() before query().")

        # Normalize + spell correct
        
        # Normalize + spell correct
        
        user_query = self._normalize_query(user_query)
        user_query = " ".join(normalize_text(user_query))
        user_query = self._correct_spelling(user_query)

        metrics: List[StageMetric] = []

        # Dense
        with StageTimer("Dense Retrieval") as t:
            dense_res = self.dense.retrieve(user_query, config.TOP_K_RETRIEVE)
        metrics.append(t.metric)

        # Sparse
        with StageTimer("Sparse Retrieval") as t:
            sparse_res = self.sparse.retrieve(user_query, config.TOP_K_RETRIEVE)
        metrics.append(t.metric)

        # Fusion
        with StageTimer("RRF Fusion") as t:
            fused = self.fusion.fuse(dense_res, sparse_res, config.TOP_K_RETRIEVE)
        metrics.append(t.metric)

        # Rerank
        with StageTimer("Reranking") as t:
            reranked = self.reranker.rerank(user_query, fused, config.TOP_K_RERANK)
        metrics.append(t.metric)

        # Relevance guard
        if not reranked:
            return RAGResponse(
                query=user_query,
                answer="The answer to your question was not found in the uploaded documents.",
                retrieved_chunks=[],
                sources=[],
                stage_metrics=metrics
            )

        # ── FIX: Adaptive threshold based on whether CrossEncoder is active ──
        # CrossEncoder scores: typically -10 to +10 (use threshold ~-3)
        # Jaccard fallback scores: 0.0 to 1.0 (use threshold ~0.06)
        top_score = reranked[0][1]
        threshold = -3.0 if self.reranker.use_ce else 0.06

        if top_score < threshold:
            return RAGResponse(
                query=user_query,
                answer="The answer to your question was not found in the uploaded documents.",
                retrieved_chunks=[],
                sources=[],
                stage_metrics=metrics
            )

        chunks = [
            RetrievedChunk(doc.doc_id, doc.content, doc.source, float(sc), "hybrid")
            for doc, sc in reranked
        ]

        mode = self._detect_answer_mode(user_query)
        with StageTimer("LLM Generation") as t:
            answer = self.generator.generate(user_query, chunks, mode)
        metrics.append(t.metric)

        self.perf.print_stage_report(metrics)
        self.perf.record(metrics)

        return RAGResponse(
            query=user_query,
            answer=answer,
            retrieved_chunks=chunks,
            sources=list({c.source for c in chunks}),
            stage_metrics=metrics
        )

    def display_response(self, response: RAGResponse):

        print("\n" + "─" * 55)
        print(f"  QUERY : {response.query}")
        print("─" * 55)
        print(f"  ANSWER:\n  {response.answer}")
        print("─" * 55)
        print(f"  SOURCES: {', '.join(response.sources)}")
        print("─" * 55)