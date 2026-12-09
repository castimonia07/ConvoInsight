
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------
# PROJECT PATHS AND ENVIRONMENT
# ---------------------------------------------------------

# Resolve the project root so this script works when executed
# using: python evaluation/evaluate.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python's import path so core modules
# can be imported when this file is executed directly.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load API keys from the project's .env file.
load_dotenv(PROJECT_ROOT / ".env")

DATASET_PATH = PROJECT_ROOT / "evaluation" / "dataset" / "golden_dataset.jsonl"

TRANSCRIPTS_DIR = (
    PROJECT_ROOT / "evaluation" / "dataset" / "transcripts"
)

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

RESULTS_PATH = RESULTS_DIR / "baseline_results.jsonl"


# Import the existing RAG components after setting project paths.
from core.rag_engine import build_rag_components


# ---------------------------------------------------------
# DATASET LOADING
# ---------------------------------------------------------

def load_golden_dataset():
    """
    Load golden test cases from JSONL.

    Each line represents one independent evaluation question.
    """

    test_cases = []

    with DATASET_PATH.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            # Ignore empty lines.
            if not line.strip():
                continue

            try:
                test_case = json.loads(line)

                test_cases.append(test_case)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                )

    return test_cases


# ---------------------------------------------------------
# BASELINE EVALUATION
# ---------------------------------------------------------

def run_baseline_evaluation():
    """
    Execute the existing RAG pipeline against the golden dataset.

    For every question:
    1. Retrieve relevant transcript chunks.
    2. Generate an answer using the existing LLM.
    3. Capture retrieved context and generated answer.
    4. Save the results for later DeepEval scoring.
    """

    # Check whether the golden dataset exists.
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {DATASET_PATH}"
        )

    # Create the output directory if it does not exist.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load all golden questions.
    test_cases = load_golden_dataset()

    if not test_cases:
        raise ValueError("Golden dataset is empty.")

    print(f"Loaded {len(test_cases)} golden test cases.")

    # Cache RAG components by meeting ID.
    # This prevents rebuilding the same vector store for every question.
    meeting_components = {}

    baseline_results = []

    # Process each golden test case.
    for index, test_case in enumerate(test_cases, start=1):

        question_id = test_case["id"]
        meeting_id = test_case["meeting_id"]
        question = test_case["input"]

        print("\n" + "=" * 60)
        print(f"Test case: {index}/{len(test_cases)}")
        print(f"Question ID: {question_id}")
        print(f"Meeting ID: {meeting_id}")
        print(f"Question: {question}")

        # -------------------------------------------------
        # STEP 1: LOAD OR BUILD MEETING-SPECIFIC RAG COMPONENTS
        # -------------------------------------------------

        if meeting_id not in meeting_components:

            # Each meeting must have its own saved transcript.
            transcript_path = (
                TRANSCRIPTS_DIR / f"{meeting_id}.txt"
            )

            if not transcript_path.exists():
                raise FileNotFoundError(
                    f"Transcript not found for {meeting_id}: "
                    f"{transcript_path}"
                )

            # Read the original transcript.
            transcript = transcript_path.read_text(
                encoding="utf-8"
            )

            if not transcript.strip():
                raise ValueError(
                    f"Transcript is empty for {meeting_id}"
                )

            print(f"Building RAG components for {meeting_id}...")

            # Build the vector store, retriever and RAG chain.
            # This happens only once for each unique meeting ID.
            rag_chain, retriever = build_rag_components(
                transcript=transcript,
                meeting_id=meeting_id,
                source="golden_dataset"
            )

            meeting_components[meeting_id] = {
                "rag_chain": rag_chain,
                "retriever": retriever
            }

        # Retrieve the components for the current meeting.
        rag_chain = meeting_components[meeting_id]["rag_chain"]
        retriever = meeting_components[meeting_id]["retriever"]

        # -------------------------------------------------
        # STEP 2: RETRIEVE ACTUAL CONTEXT
        # -------------------------------------------------

        # Capture the actual Document objects returned by ChromaDB.
        retrieved_docs = retriever.invoke(question)

        # Extract text for later DeepEval evaluation.
        retrieval_context = [
            doc.page_content for doc in retrieved_docs
        ]

        print(f"Retrieved chunks: {len(retrieval_context)}")

        # -------------------------------------------------
        # STEP 3: GENERATE ANSWER
        # -------------------------------------------------

        # Run the existing RAG chain using the same question.
        # The chain performs its own retrieval using the same
        # meeting-specific retriever and search configuration.
        actual_output = rag_chain.invoke(question)

        print(f"Generated answer: {actual_output}")

        # -------------------------------------------------
        # STEP 4: STORE BASELINE RESULT
        # -------------------------------------------------

        result = {
            "id": question_id,
            "meeting_id": meeting_id,
            "input": question,
            "expected_output": test_case["expected_output"],
            "expected_context": test_case["expected_context"],
            "answerable": test_case["answerable"],
            "category": test_case["category"],
            "actual_output": actual_output,
            "retrieval_context": retrieval_context
        }

        baseline_results.append(result)

    # -----------------------------------------------------
    # STEP 5: SAVE BASELINE RESULTS
    # -----------------------------------------------------

    # Write one JSON object per line.
    # This overwrites the previous baseline file on each run.
    with RESULTS_PATH.open("w", encoding="utf-8") as file:

        for result in baseline_results:
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    print("\n" + "=" * 60)
    print("BASELINE DATA COLLECTION COMPLETED")
    print(f"Total test cases: {len(baseline_results)}")
    print(f"Results saved to: {RESULTS_PATH}")
    print("=" * 60)


# ---------------------------------------------------------
# MAIN ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    run_baseline_evaluation()
