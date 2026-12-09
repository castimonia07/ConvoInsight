import sys
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from core.vector_store import build_vector_store, get_retriever

load_dotenv()


transcript_path = Path("evaluation/dataset/transcripts/meeting_001.txt")
transcript = transcript_path.read_text(encoding="utf-8")

# Separate ID: does not overwrite meeting_001
test_meeting_id = "contextual_test_001"

print("Building contextualized vector store...")
vector_store = build_vector_store(
    transcript=transcript,
    meeting_id=test_meeting_id,
    source="contextual_test"
)

print("Creating hybrid retriever...")
retriever = get_retriever(
    vector_store=vector_store,
    k=5,
    meeting_id=test_meeting_id
)

query = "What experience does the candidate have with AI applications?"

print(f"\nQuery: {query}")
docs = retriever.invoke(query)

print(f"\nRetrieved {len(docs)} chunks")

for i, doc in enumerate(docs, 1):
    print(f"\n--- Result {i} ---")
    print("Meeting ID:", doc.metadata.get("meeting_id"))
    print("Chunk index:", doc.metadata.get("chunk_index"))
    print("Original content:")
    print(doc.page_content[:700])

assert len(docs) > 0, "No chunks retrieved"
assert all(
    doc.metadata.get("meeting_id") == test_meeting_id
    for doc in docs
), "Meeting isolation failed"

print("\nContextual retrieval integration test passed.")