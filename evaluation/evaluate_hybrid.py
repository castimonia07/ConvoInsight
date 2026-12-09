
import sys
import json
from pathlib import Path

from dotenv import load_dotenv

# Add the project root so imports work when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.vector_store import load_vector_store, get_retriever
from core.rag_engine import create_rag_chain


load_dotenv()

# Support either location in case your dataset is stored at the project root
# of evaluation/ or inside evaluation/dataset/.
DATASET_CANDIDATES = [
    PROJECT_ROOT / "evaluation" / "dataset" / "golden_dataset.jsonl",
    PROJECT_ROOT / "evaluation" / "golden_dataset.jsonl",
]

DATASET_PATH = next(
    (path for path in DATASET_CANDIDATES if path.exists()),
    None
)

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
OUTPUT_PATH = RESULTS_DIR / "hybrid_results.jsonl"


def load_golden_dataset():
    """Load all golden test cases from JSONL."""
    if DATASET_PATH is None:
        raise FileNotFoundError("golden_dataset.jsonl was not found.")

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    # Load the golden questions and existing Chroma collection.
    test_cases = load_golden_dataset()
    vector_store = load_vector_store()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Cache retrievers and RAG chains by meeting ID.
    retrievers = {}
    rag_chains = {}

    print(f"Loaded {len(test_cases)} golden test cases.")
    print("Starting hybrid evaluation...")

    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:

        for index, case in enumerate(test_cases, start=1):
            question_id = case["id"]
            meeting_id = case["meeting_id"]
            question = case["input"]

            print(f"\nEvaluating {index}/{len(test_cases)}: {question_id}")

            try:
                # Create one meeting-isolated hybrid retriever per meeting.
                if meeting_id not in retrievers:
                    retrievers[meeting_id] = get_retriever(
                        vector_store=vector_store,
                        k=5,
                        meeting_id=meeting_id
                    )

                    rag_chains[meeting_id] = create_rag_chain(
                        retrievers[meeting_id]
                    )

                retriever = retrievers[meeting_id]
                rag_chain = rag_chains[meeting_id]

                # Capture the retrieved chunks for retrieval evaluation.
                retrieved_docs = retriever.invoke(question)

                # Verify that no other meeting's chunks were retrieved.
                for doc in retrieved_docs:
                    assert doc.metadata.get("meeting_id") == meeting_id

                # Generate an answer using the hybrid RAG chain.
                actual_output = rag_chain.invoke(question)

                # Store results in the same general schema as baseline results.
                result = {
                    "id": question_id,
                    "meeting_id": meeting_id,
                    "input": question,
                    "expected_output": case["expected_output"],
                    "expected_context": case.get("expected_context", []),
                    "answerable": case.get("answerable", True),
                    "category": case.get("category", "factual"),
                    "actual_output": actual_output,
                    "retrieval_context": [
                        doc.page_content for doc in retrieved_docs
                    ]
                }

                output_file.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )
                output_file.flush()

                print(f"Answer generated. Retrieved: {len(retrieved_docs)}")

            except Exception as error:
                print(f"Failed {question_id}: {error}")

    # Count successfully generated evaluation records.
    successful_count = sum(
        1 for line in OUTPUT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )

    print("\n" + "=" * 55)
    print(f"Successful records: {successful_count}/{len(test_cases)}")

    if successful_count == len(test_cases):
        print("HYBRID EVALUATION COMPLETED")
    else:
        print("HYBRID EVALUATION INCOMPLETE")

    print(f"Results saved to: {OUTPUT_PATH}")
    print("=" * 55)


if __name__ == "__main__":
    main()
