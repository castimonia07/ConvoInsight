
from core.vector_store import load_vector_store, get_retriever


# Use an existing meeting ID from your ChromaDB collection.
MEETING_ID = "meeting_001"

# Test question based on the meeting transcript.
QUERY = "How did the candidate initially describe the difference between an LLM and an agent?"


def main():

    # 1. Load the existing persistent ChromaDB store.
    vector_store = load_vector_store()

    # 2. Build the complete retriever.
    # This initializes BM25 and the Cross-Encoder.
    retriever = get_retriever(
        vector_store=vector_store,
        k=5,
        meeting_id=MEETING_ID
    )

    # 3. Execute hybrid retrieval + RRF + reranking.
    results = retriever.invoke(QUERY)

    # 4. Inspect the final documents.
    print("\n========== INTEGRATED RETRIEVAL ==========\n")

    print(f"Query: {QUERY}")
    print(f"Final documents: {len(results)}\n")

    for rank, doc in enumerate(results, start=1):

        print(f"Rank: {rank}")
        print(f"Chunk index: {doc.metadata.get('chunk_index')}")
        print(f"Meeting ID: {doc.metadata.get('meeting_id')}")
        print(f"Rerank score: {doc.metadata.get('rerank_score')}")
        print(f"Content: {doc.page_content[:500]}")
        print("-" * 70)


if __name__ == "__main__":
    main()
