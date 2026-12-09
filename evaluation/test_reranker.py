import sys
from pathlib import Path

# Get the project root directory (ConvoInsight).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python's module search path.
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.documents import Document
from core.reranker import CrossEncoderReranker



# Sample query
query = "What machine learning models were used for fraud detection?"


# Create sample documents with different relevance levels.
documents = [
    Document(
        page_content="The team used XGBoost and Random Forest models "
                     "to detect suspicious financial transactions.",
        metadata={"chunk_index": 0}
    ),
    Document(
        page_content="The meeting started with introductions and "
                     "discussion about the project timeline.",
        metadata={"chunk_index": 1}
    ),
    Document(
        page_content="Fraud detection was implemented using machine "
                     "learning models including XGBoost.",
        metadata={"chunk_index": 2}
    ),
    Document(
        page_content="The team discussed dashboard design and "
                     "Power BI visualizations.",
        metadata={"chunk_index": 3}
    )
]


# Initialize the reranker.
reranker = CrossEncoderReranker(device="cpu")


# Rerank the documents and retain the top 3.
results = reranker.rerank(
    query=query,
    documents=documents,
    top_k=3
)


# Display ranked documents and their scores.
print("\n========== RERANKING RESULTS ==========\n")

for rank, doc in enumerate(results, start=1):
    print(f"Rank: {rank}")
    print(f"Score: {doc.metadata['rerank_score']:.4f}")
    print(f"Chunk: {doc.page_content}")
    print("-" * 60)
