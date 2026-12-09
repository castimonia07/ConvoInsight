
import sys
import json
from pathlib import Path

from dotenv import load_dotenv

# Add project root to Python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

load_dotenv()

from core.vector_store import build_vector_store, get_retriever
from core.rag_engine import create_rag_chain

DATASET_PATH = ROOT_DIR / "evaluation/dataset/golden_dataset.jsonl"
TRANSCRIPT_PATH = ROOT_DIR / "evaluation/dataset/transcripts/meeting_001.txt"
RESULTS_PATH = ROOT_DIR / "evaluation/results/contextual_results.jsonl"

MEETING_ID = "contextual_eval_001"


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    print("Loading transcript and golden dataset...")

    transcript = TRANSCRIPT_PATH.read_text(encoding="utf-8")
    test_cases = load_dataset()

    print(f"Loaded {len(test_cases)} test cases.")

    # Build a separate contextualized index.
    # This does not overwrite meeting_001 or contextual_test_001.
    print("\nBuilding contextualized vector store...")

    vector_store = build_vector_store(
        transcript=transcript,
        meeting_id=MEETING_ID,
        source="contextual_evaluation"
    )

    retriever = get_retriever(
        vector_store=vector_store,
        k=5,
        meeting_id=MEETING_ID
    )

    rag_chain = create_rag_chain(retriever)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    completed = 0

    with open(RESULTS_PATH, "w", encoding="utf-8") as output_file:
        for index, case in enumerate(test_cases, start=1):
            question = case["input"]

            print(f"\n[{index}/{len(test_cases)}] {question}")

            try:
                # Capture retrieved context for evaluation
                retrieved_docs = retriever.invoke(question)

                retrieval_context = [
                    doc.page_content for doc in retrieved_docs
                ]

                # Generate answer using the same retrieved context
                actual_output = rag_chain.invoke(question)

                result = {
                    "id": case["id"],
                    "meeting_id": case["meeting_id"],
                    "input": question,
                    "expected_output": case["expected_output"],
                    "actual_output": actual_output,
                    "expected_context": case["expected_context"],
                    "retrieval_context": retrieval_context,
                    "answerable": case["answerable"],
                    "category": case["category"]
                }

                output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                output_file.flush()

                completed += 1
                print("Answer:", actual_output[:250])

            except Exception as error:
                print(f"Error on {case['id']}: {error}")

    print("\nEvaluation run completed.")
    print(f"Successful cases: {completed}/{len(test_cases)}")
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
