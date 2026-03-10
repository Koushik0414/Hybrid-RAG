"""
evaluator.py — Evaluate RAG pipeline quality
=============================================
Metrics:
  - Answer Relevance   : Is the answer relevant to the query?
  - Context Recall     : Are the right chunks retrieved?
  - Faithfulness       : Does the answer stay within retrieved context?
  - Mean Reciprocal Rank (MRR)
"""

from typing import List, Dict
from dataclasses import dataclass
import numpy as np


@dataclass
class EvalResult:
    query: str
    answer_relevance: float
    context_recall: float
    faithfulness: float
    mrr: float


class RAGEvaluator:
    """
    Lightweight evaluation without external dependencies.
    For production, use the `ragas` library.
    """

    def _token_overlap(self, text_a: str, text_b: str) -> float:
        """Simple token overlap as a proxy for semantic similarity."""
        a_tokens = set(text_a.lower().split())
        b_tokens = set(text_b.lower().split())
        if not a_tokens or not b_tokens:
            return 0.0
        return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)

    def answer_relevance(self, query: str, answer: str) -> float:
        """How relevant is the answer to the query?"""
        return self._token_overlap(query, answer)

    def context_recall(self, answer: str, chunks: List[str]) -> float:
        """What fraction of answer tokens appear in retrieved context?"""
        if not chunks:
            return 0.0
        answer_tokens = set(answer.lower().split())
        context_tokens = set(" ".join(chunks).lower().split())
        if not answer_tokens:
            return 0.0
        return len(answer_tokens & context_tokens) / len(answer_tokens)

    def faithfulness(self, answer: str, chunks: List[str]) -> float:
        """
        Proxy: overlap between answer and retrieved chunks.
        High faithfulness = answer is grounded in context.
        """
        return self.context_recall(answer, chunks)

    def mrr(self, relevant_doc_id: str, retrieved_ids: List[str]) -> float:
        """Mean Reciprocal Rank — position of first relevant result."""
        for rank, doc_id in enumerate(retrieved_ids, 1):
            if doc_id == relevant_doc_id:
                return 1.0 / rank
        return 0.0

    def evaluate(
        self,
        query: str,
        answer: str,
        retrieved_chunks: List[str],
        retrieved_ids: List[str] = None,
        relevant_doc_id: str = None
    ) -> EvalResult:
        ar = self.answer_relevance(query, answer)
        cr = self.context_recall(answer, retrieved_chunks)
        fa = self.faithfulness(answer, retrieved_chunks)
        mrr_score = self.mrr(relevant_doc_id, retrieved_ids) if relevant_doc_id and retrieved_ids else 0.0

        return EvalResult(
            query=query,
            answer_relevance=round(ar, 4),
            context_recall=round(cr, 4),
            faithfulness=round(fa, 4),
            mrr=round(mrr_score, 4)
        )

    def evaluate_batch(self, test_cases: List[Dict]) -> Dict:
        """
        test_cases: list of dicts with keys:
            query, answer, retrieved_chunks (list of str),
            retrieved_ids (optional), relevant_doc_id (optional)
        """
        results = []
        for tc in test_cases:
            result = self.evaluate(
                query=tc["query"],
                answer=tc["answer"],
                retrieved_chunks=tc.get("retrieved_chunks", []),
                retrieved_ids=tc.get("retrieved_ids"),
                relevant_doc_id=tc.get("relevant_doc_id")
            )
            results.append(result)

        avg_ar = np.mean([r.answer_relevance for r in results])
        avg_cr = np.mean([r.context_recall for r in results])
        avg_fa = np.mean([r.faithfulness for r in results])
        avg_mrr = np.mean([r.mrr for r in results])

        print("\n═══ EVALUATION REPORT ═══")
        for r in results:
            print(f"Query: {r.query[:50]}...")
            print(f"  Answer Relevance : {r.answer_relevance:.4f}")
            print(f"  Context Recall   : {r.context_recall:.4f}")
            print(f"  Faithfulness     : {r.faithfulness:.4f}")
            print(f"  MRR              : {r.mrr:.4f}")
            print()

        print("─── AVERAGES ───")
        print(f"  Avg Answer Relevance : {avg_ar:.4f}")
        print(f"  Avg Context Recall   : {avg_cr:.4f}")
        print(f"  Avg Faithfulness     : {avg_fa:.4f}")
        print(f"  Avg MRR              : {avg_mrr:.4f}")

        return {
            "results": results,
            "averages": {
                "answer_relevance": avg_ar,
                "context_recall": avg_cr,
                "faithfulness": avg_fa,
                "mrr": avg_mrr
            }
        }
