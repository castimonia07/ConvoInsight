
import os
import sys
import json
import time
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

# Disable DeepEval telemetry.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

DATASET_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "dataset"
    / "golden_dataset.jsonl"
)

BASELINE_OUTPUT = RESULTS_DIR / "baseline_reranking_eval.jsonl"
RERANKED_OUTPUT = RESULTS_DIR / "reranked_eval.jsonl"
COMPARISON_OUTPUT = RESULTS_DIR / "reranking_comparison.json"

TOP_K = 5

# Delay between judge metric calls.
# Increase this if Groq returns rate-limit errors.
METRIC_DELAY = 3


# ---------------------------------------------------------
# PROJECT IMPORTS
# ---------------------------------------------------------

from core.vector_store import load_vector_store, get_retriever
from core.rag_engine import create_rag_chain

from evaluation.judge import judge

from deepeval.test_case import LLMTestCase

from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    AnswerCorrectnessMetric,
    HallucinationMetric
)


# ---------------------------------------------------------
# DATASET UTILITIES
# ---------------------------------------------------------

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {DATASET_PATH}"
        )

    records = []

    with DATASET_PATH.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                )

    if not records:
        raise ValueError("Golden dataset is empty.")

    return records


def save_jsonl(path, records):

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:

        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def load_existing_results(path):

    if not path.exists():
        return {}

    existing = {}

    with path.open("r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                record = json.loads(line)
                existing[record["id"]] = record

    return existing


# ---------------------------------------------------------
# NORMALIZE RAG OUTPUT
# ---------------------------------------------------------

def normalize_answer(output):

    # Some chains return a string, others return a dictionary.
    if isinstance(output, str):
        return output

    if isinstance(output, dict):

        for key in ("answer", "output", "response", "result"):
            if key in output:
                return str(output[key])

    return str(output)


# ---------------------------------------------------------
# DEEPEVAL METRIC CONFIGURATION
# ---------------------------------------------------------

def create_metrics():

    # Each metric uses the same Groq-based judge.
    return {
        "contextual_precision": ContextualPrecisionMetric(
            threshold=None,
            model=judge,
            include_reason=True,
            async_mode=False
        ),

        "contextual_recall": ContextualRecallMetric(
            threshold=None,
            model=judge,
            include_reason=True,
            async_mode=False
        ),

        "contextual_relevancy": ContextualRelevancyMetric(
            threshold=None,
            model=judge,
            include_reason=True,
            async_mode=False
        ),

        "faithfulness": FaithfulnessMetric(
            threshold=None,
            model=judge,
            include_reason=True,
            async_mode=False
        ),

        "answer_relevancy": AnswerRelevancyMetric(
            threshold=None,
            model=judge,
            include_reason=True,
            async_mode=False
        ),

        "answer_correctness": AnswerCorrectnessMetric(
            threshold=None,
            model=judge,
            include_reason=True,
            async_mode=False
        ),

        "hallucination": HallucinationMetric(
            threshold=None,
            model=judge,
            include_reason=True,
            async_mode=False
        )
    }


# ---------------------------------------------------------
# CREATE DEEPEVAL TEST CASE
# ---------------------------------------------------------

def create_test_case(record):

    context = record.get("retrieval_context", [])

    return LLMTestCase(
        input=record["input"],
        actual_output=record["actual_output"],
        expected_output=record.get("expected_output", ""),
        retrieval_context=context,
        context=context
    )


# ---------------------------------------------------------
# EVALUATE ONE QUESTION
# ---------------------------------------------------------

def evaluate_metrics(record):

    test_case = create_test_case(record)
    metrics = create_metrics()

    answerable = record.get("answerable", True)

    metric_results = {}

    # Unanswerable questions should not be scored using
    # reference-dependent retrieval precision/recall.
    if answerable:

        selected_metrics = [
            "contextual_precision",
            "contextual_recall",
            "contextual_relevancy",
            "faithfulness",
            "answer_relevancy",
            "answer_correctness",
            "hallucination"
        ]

    else:

        # For unanswerable questions, focus on whether the
        # answer stays grounded and avoids fabricated claims.
        selected_metrics = [
            "contextual_relevancy",
            "faithfulness",
            "answer_relevancy",
            "answer_correctness",
            "hallucination"
        ]

    for metric_name in selected_metrics:

        print(f"\nRunning {metric_name}...")

        try:

            metric = metrics[metric_name]

            metric.measure(test_case)

            score = metric.score

            # Preserve null scores as failures, not zero scores.
            if score is not None:
                score = float(score)

            metric_results[metric_name] = {
                "score": score,
                "reason": metric.reason
            }

            print(f"Score: {score}")
            print(f"Reason: {metric.reason}")

        except Exception as error:

            metric_results[metric_name] = {
                "score": None,
                "reason": str(error)
            }

            print(f"Metric failed: {metric_name}")
            print(error)

        time.sleep(METRIC_DELAY)

    return metric_results


# ---------------------------------------------------------
# RUN ONE RETRIEVAL CONFIGURATION
# ---------------------------------------------------------

def evaluate_pipeline(
    pipeline_name,
    use_reranker,
    vector_store,
    test_cases,
    output_path
):

    existing_results = load_existing_results(output_path)

    # Cache retrievers and chains by meeting ID.
    retrievers = {}
    rag_chains = {}

    print("\n" + "=" * 70)
    print(f"STARTING {pipeline_name.upper()} EVALUATION")
    print(f"Reranker enabled: {use_reranker}")
    print(f"Total questions: {len(test_cases)}")
    print("=" * 70)

    for index, case in enumerate(test_cases, start=1):

        question_id = case["id"]
        meeting_id = case["meeting_id"]
        question = case["input"]

        previous = existing_results.get(question_id, {})

        # Skip a fully completed record when resuming.
        if previous.get("completed") is True:

            print(f"Skipping completed question: {question_id}")
            continue

        print(
            f"\n[{pipeline_name}] "
            f"{index}/{len(test_cases)}: {question_id}"
        )

        try:

            # Create one retriever per meeting.
            if meeting_id not in retrievers:

                retrievers[meeting_id] = get_retriever(
                    vector_store=vector_store,
                    k=TOP_K,
                    meeting_id=meeting_id,
                    use_reranker=use_reranker
                )

                rag_chains[meeting_id] = create_rag_chain(
                    retrievers[meeting_id]
                )

            retriever = retrievers[meeting_id]
            rag_chain = rag_chains[meeting_id]

            # Measure retrieval latency independently.
            retrieval_start = time.perf_counter()

            retrieved_docs = retriever.invoke(question)

            retrieval_latency = (
                time.perf_counter() - retrieval_start
            )

            # Verify meeting-level isolation.
            for doc in retrieved_docs:

                if doc.metadata.get("meeting_id") != meeting_id:
                    raise ValueError(
                        "Cross-meeting retrieval detected."
                    )

            # Generate the answer using the existing RAG chain.
            # This invokes the retriever again inside the chain.
            generation_start = time.perf_counter()

            actual_output = normalize_answer(
                rag_chain.invoke(question)
            )

            total_chain_time = (
                time.perf_counter() - generation_start
            )

            # Save timing information separately.
            # The chain time includes its own retrieval operation.
            result = {
                "id": question_id,
                "meeting_id": meeting_id,
                "input": question,
                "expected_output": case.get("expected_output", ""),
                "expected_context": case.get("expected_context", []),
                "answerable": case.get("answerable", True),
                "category": case.get("category", "factual"),
                "actual_output": actual_output,
                "retrieval_context": [
                    doc.page_content for doc in retrieved_docs
                ],
                "retrieved_chunk_indices": [
                    doc.metadata.get("chunk_index")
                    for doc in retrieved_docs
                ],
                "rerank_scores": [
                    doc.metadata.get("rerank_score")
                    for doc in retrieved_docs
                ],
                "timing": {
                    "retrieval_seconds": round(
                        retrieval_latency, 4
                    ),
                    "chain_seconds": round(
                        total_chain_time, 4
                    )
                },
                "metrics": {},
                "completed": False
            }

            print(f"Retrieved documents: {len(retrieved_docs)}")
            print(f"Retrieval time: {retrieval_latency:.3f}s")
            print(f"Chain time: {total_chain_time:.3f}s")

            # Run model-based evaluation metrics.
            result["metrics"] = evaluate_metrics(result)

            result["completed"] = True

            existing_results[question_id] = result

            # Save after each question.
            save_jsonl(
                output_path,
                list(existing_results.values())
            )

        except Exception as error:

            print(f"Question failed: {question_id}")
            print(error)

            # Save the failure so it can be inspected.
            existing_results[question_id] = {
                "id": question_id,
                "meeting_id": meeting_id,
                "input": question,
                "completed": False,
                "error": str(error),
                "metrics": {}
            }

            save_jsonl(
                output_path,
                list(existing_results.values())
            )

    return existing_results


# ---------------------------------------------------------
# COMPARISON REPORT
# ---------------------------------------------------------

def generate_comparison(baseline, reranked, test_cases):

    metric_names = [
        "contextual_precision",
        "contextual_recall",
        "contextual_relevancy",
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
        "hallucination"
    ]

    comparison = {}

    print("\n" + "=" * 85)
    print("BASELINE VS RERANKING COMPARISON")
    print("=" * 85)

    print(
        f"{'Metric':<25}"
        f"{'Baseline':<15}"
        f"{'Reranked':<15}"
        f"{'Difference':<15}"
        f"{'N':<8}"
    )

    print("-" * 85)

    for metric_name in metric_names:

        baseline_scores = []
        reranked_scores = []
        matched_ids = []

        for case in test_cases:

            question_id = case["id"]

            baseline_record = baseline.get(question_id, {})
            reranked_record = reranked.get(question_id, {})

            baseline_score = (
                baseline_record.get("metrics", {})
                .get(metric_name, {})
                .get("score")
            )

            reranked_score = (
                reranked_record.get("metrics", {})
                .get(metric_name, {})
                .get("score")
            )

            if (
                isinstance(baseline_score, (int, float))
                and isinstance(reranked_score, (int, float))
            ):

                baseline_scores.append(baseline_score)
                reranked_scores.append(reranked_score)
                matched_ids.append(question_id)

        if matched_ids:

            baseline_avg = mean(baseline_scores)
            reranked_avg = mean(reranked_scores)

            difference = reranked_avg - baseline_avg

            baseline_avg = round(baseline_avg, 4)
            reranked_avg = round(reranked_avg, 4)
            difference = round(difference, 4)

        else:

            baseline_avg = None
            reranked_avg = None
            difference = None

        comparison[metric_name] = {
            "baseline_average": baseline_avg,
            "reranked_average": reranked_avg,
            "difference": difference,
            "valid_question_count": len(matched_ids),
            "matched_question_ids": matched_ids
        }

        print(
            f"{metric_name:<25}"
            f"{str(baseline_avg):<15}"
            f"{str(reranked_avg):<15}"
            f"{str(difference):<15}"
            f"{len(matched_ids):<8}"
        )

    print("-" * 85)

    report = {
        "total_questions": len(test_cases),
        "baseline_completed": sum(
            1 for case in test_cases
            if baseline.get(case["id"], {}).get("completed")
        ),
        "reranked_completed": sum(
            1 for case in test_cases
            if reranked.get(case["id"], {}).get("completed")
        ),
        "comparison": comparison
    }

    # Add latency comparison.
    for pipeline_name, results in [
        ("baseline", baseline),
        ("reranked", reranked)
    ]:

        retrieval_times = []
        chain_times = []

        for case in test_cases:

            timing = results.get(
                case["id"], {}
            ).get("timing", {})

            if timing:

                if timing.get("retrieval_seconds") is not None:
                    retrieval_times.append(
                        timing["retrieval_seconds"]
                    )

                if timing.get("chain_seconds") is not None:
                    chain_times.append(
                        timing["chain_seconds"]
                    )

        report[f"{pipeline_name}_latency"] = {
            "average_retrieval_seconds": (
                round(mean(retrieval_times), 4)
                if retrieval_times else None
            ),
            "average_chain_seconds": (
                round(mean(chain_times), 4)
                if chain_times else None
            )
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with COMPARISON_OUTPUT.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nComparison saved: {COMPARISON_OUTPUT}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load the complete golden dataset.
    test_cases = load_dataset()

    print(f"Golden dataset questions: {len(test_cases)}")

    # Load ChromaDB only once.
    vector_store = load_vector_store()

    # Run baseline hybrid retrieval.
    baseline_results = evaluate_pipeline(
        pipeline_name="baseline_hybrid",
        use_reranker=False,
        vector_store=vector_store,
        test_cases=test_cases,
        output_path=BASELINE_OUTPUT
    )

    # Run hybrid retrieval with Cross-Encoder reranking.
    reranked_results = evaluate_pipeline(
        pipeline_name="hybrid_reranked",
        use_reranker=True,
        vector_store=vector_store,
        test_cases=test_cases,
        output_path=RERANKED_OUTPUT
    )

    # Compare only matching valid scores.
    generate_comparison(
        baseline=baseline_results,
        reranked=reranked_results,
        test_cases=test_cases
    )

    print("\n" + "=" * 70)
    print("RERANKING EVALUATION FINISHED")
    print(f"Baseline results: {BASELINE_OUTPUT}")
    print(f"Reranked results: {RERANKED_OUTPUT}")
    print(f"Comparison: {COMPARISON_OUTPUT}")
    print("=" * 70)


if __name__ == "__main__":
    main()
