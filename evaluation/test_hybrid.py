
import sys
from pathlib import Path

# Add the project root directory to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import after adding the project root.
from core.vector_store import load_vector_store, get_retriever


# Use the meeting ID from your golden dataset.
MEETING_ID = "meeting_001"

def main():
    vector_store = load_vector_store()

    retriever = get_retriever(
        vector_store=vector_store,
        k=5,
        meeting_id=MEETING_ID
    )

    # Test a query that includes important technical keywords.
    question = "What parameters must a search flights tool definition include?"

    results = retriever.invoke(question)

    print("\nHYBRID RETRIEVAL RESULTS")
    print("=" * 60)

    for index, doc in enumerate(results, start=1):
        print(f"\nRank: {index}")
        print(f"Meeting ID: {doc.metadata.get('meeting_id')}")
        print(f"Chunk Index: {doc.metadata.get('chunk_index')}")
        print(f"Content: {doc.page_content}")

        # Ensure no other meeting's content is returned.
        assert doc.metadata.get("meeting_id") == MEETING_ID

    print("\nHybrid retrieval test passed.")

if __name__ == "__main__":
    main()