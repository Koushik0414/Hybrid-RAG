"""
main.py — Complete Hybrid RAG Demo
===================================
Run: python main.py
"""

from hybrid_rag import HybridRAGPipeline
from document_loader import load_documents


def main():

    print("\n" + "█" * 65)
    print("  Optimized Domain-Specific Knowledge Retrieval")
    print("  Hybrid RAG Architecture — Complete Demo")
    print("█" * 65)

    # Initialize pipeline
    pipeline = HybridRAGPipeline()

    # Load documents from folder
    documents = load_documents("documents")

    if not documents:
        print("\nNo documents found. Please add files to the 'documents' folder.")
        return

    # Ingest into pipeline
    pipeline.ingest(documents)

    print("\n" + "═" * 65)
    print("  INTERACTIVE MODE")
    print("  Type your query and press Enter.")
    print("  Type 'quit' to exit.")
    print("═" * 65)

    # Interactive loop
    while True:
        try:
            q = input("\n❓ Your Query: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if q.lower() in ("quit", "exit", "q", ""):
            print("Exiting. Goodbye!")
            break

        response = pipeline.query(
            user_query=q,
            relevant_ids=None,
            show_comparison=True
        )

        pipeline.display_response(response)


if __name__ == "__main__":
    main()