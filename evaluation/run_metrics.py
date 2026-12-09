
# import json
# import sys
# import time
# from pathlib import Path

# from dotenv import load_dotenv

# # ---------------------------------------------------------
# # PROJECT CONFIGURATION
# # ---------------------------------------------------------

# PROJECT_ROOT = Path(__file__).resolve().parent.parent

# if str(PROJECT_ROOT) not in sys.path:
#     sys.path.insert(0, str(PROJECT_ROOT))

# load_dotenv(PROJECT_ROOT / ".env")

# RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

# PIPELINES = {
#     "baseline": {
#         "input": RESULTS_DIR / "baseline_results.jsonl",
#         "output": RESULTS_DIR / "baseline_metrics.jsonl"
#     },
#     "hybrid": {
#         "input": RESULTS_DIR / "hybrid_results.jsonl",
#         "output": RESULTS_DIR / "hybrid_metrics.jsonl"
#     }
# }

# COMPARISON_PATH = RESULTS_DIR / "metrics_comparison.json"

# MAX_RETRIES = 3

# # ---------------------------------------------------------
# # DEEPEVAL IMPORTS
# # ---------------------------------------------------------

# from deepeval.test_case import LLMTestCase

# from deepeval.metrics import (
#     ContextualPrecisionMetric,
#     ContextualRecallMetric,
#     ContextualRelevancyMetric,
#     FaithfulnessMetric,
#     AnswerRelevancyMetric
# )

# from evaluation.judge import judge


# # ---------------------------------------------------------
# # LOAD JSONL FILE
# # ---------------------------------------------------------

# def load_jsonl(path):
#     if not path.exists():
#         raise FileNotFoundError(f"File not found: {path}")

#     records = []

#     with path.open("r", encoding="utf-8") as file:
#         for line_number, line in enumerate(file, start=1):
#             if not line.strip():
#                 continue

#             try:
#                 records.append(json.loads(line))
#             except json.JSONDecodeError as error:
#                 raise ValueError(
#                     f"Invalid JSON at line {line_number}: {error}"
#                 )

#     return records


# # ---------------------------------------------------------
# # SAVE JSONL FILE
# # ---------------------------------------------------------

# def save_jsonl(path, records):
#     path.parent.mkdir(parents=True, exist_ok=True)

#     with path.open("w", encoding="utf-8") as file:
#         for record in records:
#             file.write(
#                 json.dumps(record, ensure_ascii=False) + "\n"
#             )


# # ---------------------------------------------------------
# # CREATE DEEPEVAL TEST CASE
# # ---------------------------------------------------------

# def create_test_case(record):
#     return LLMTestCase(
#         input=record["input"],
#         actual_output=record["actual_output"],
#         expected_output=record["expected_output"],
#         retrieval_context=record["retrieval_context"]
#     )


# # ---------------------------------------------------------
# # INITIALIZE METRICS
# # ---------------------------------------------------------

# def create_metrics():
#     return {
#         "contextual_precision": ContextualPrecisionMetric(
#             threshold=None,
#             model=judge,
#             include_reason=True,
#             async_mode=False
#         ),

#         "contextual_recall": ContextualRecallMetric(
#             threshold=None,
#             model=judge,
#             include_reason=True,
#             async_mode=False
#         ),

#         "contextual_relevancy": ContextualRelevancyMetric(
#             threshold=None,
#             model=judge,
#             include_reason=True,
#             async_mode=False
#         ),

#         "faithfulness": FaithfulnessMetric(
#             threshold=None,
#             model=judge,
#             include_reason=True,
#             async_mode=False
#         ),

#         "answer_relevancy": AnswerRelevancyMetric(
#             threshold=None,
#             model=judge,
#             include_reason=True,
#             async_mode=False
#         )
#     }


# # ---------------------------------------------------------
# # RATE LIMIT RETRY
# # ---------------------------------------------------------

# def measure_with_retry(metric, test_case):

#     for attempt in range(MAX_RETRIES):

#         try:
#             metric.measure(test_case)

#             return {
#                 "score": metric.score,
#                 "reason": metric.reason
#             }

#         except Exception as error:

#             error_message = str(error)

#             is_rate_limit = (
#                 "429" in error_message
#                 or "rate_limit" in error_message.lower()
#                 or "rate limit" in error_message.lower()
#             )

#             if is_rate_limit and attempt < MAX_RETRIES - 1:
#                 wait_time = 10 * (2 ** attempt)

#                 print(
#                     f"Rate limit hit. Retrying in {wait_time} seconds..."
#                 )

#                 time.sleep(wait_time)
#                 continue

#             return {
#                 "score": None,
#                 "reason": error_message
#             }

#     return {
#         "score": None,
#         "reason": "Maximum retries exceeded."
#     }


# # ---------------------------------------------------------
# # EVALUATE ONE PIPELINE
# # ---------------------------------------------------------

# def evaluate_pipeline(pipeline_name, input_path, output_path):

#     records = load_jsonl(input_path)

#     if not records:
#         raise ValueError(f"{pipeline_name} results file is empty.")

#     # Load previous scores to support resuming.
#     existing_records = {}

#     if output_path.exists():
#         for result in load_jsonl(output_path):
#             existing_records[result["id"]] = result

#     results = list(existing_records.values())

#     print("\n" + "=" * 65)
#     print(f"EVALUATING: {pipeline_name.upper()}")
#     print(f"Total records: {len(records)}")
#     print("=" * 65)

#     for index, record in enumerate(records, start=1):

#         question_id = record["id"]

#         previous = existing_records.get(question_id, {})

#         metric_results = previous.get("metrics", {})

#         print(
#             f"\n[{pipeline_name}] "
#             f"{index}/{len(records)} - {question_id}"
#         )

#         test_case = create_test_case(record)

#         # Reference-based retrieval metrics are skipped
#         # for unanswerable questions, matching the baseline policy.
#         if record["answerable"]:
#             metric_names = [
#                 "contextual_precision",
#                 "contextual_recall",
#                 "contextual_relevancy",
#                 "faithfulness",
#                 "answer_relevancy"
#             ]
#         else:
#             metric_names = [
#                 "contextual_relevancy",
#                 "faithfulness",
#                 "answer_relevancy"
#             ]

#         metrics = create_metrics()

#         for metric_name in metric_names:

#             previous_score = metric_results.get(metric_name, {}).get("score")

#             # Do not repeat successfully completed metrics.
#             if previous_score is not None:
#                 print(f"{metric_name}: already completed ({previous_score})")
#                 continue

#             print(f"Running {metric_name}...")

#             metric_results[metric_name] = measure_with_retry(
#                 metrics[metric_name],
#                 test_case
#             )

#             score = metric_results[metric_name]["score"]

#             if score is None:
#                 print(f"{metric_name}: FAILED")
#             else:
#                 print(f"{metric_name}: {score}")

#         result = {
#             "id": question_id,
#             "meeting_id": record["meeting_id"],
#             "answerable": record["answerable"],
#             "metrics": metric_results
#         }

#         existing_records[question_id] = result

#         # Save after every question.
#         results = list(existing_records.values())
#         save_jsonl(output_path, results)

#     print(f"\nSaved: {output_path}")

#     return results


# # ---------------------------------------------------------
# # CALCULATE AGGREGATE SCORES
# # ---------------------------------------------------------

# def calculate_averages(results):

#     metric_names = [
#         "contextual_precision",
#         "contextual_recall",
#         "contextual_relevancy",
#         "faithfulness",
#         "answer_relevancy"
#     ]

#     summary = {}

#     for metric_name in metric_names:

#         scores = []

#         for record in results:
#             metric_data = record.get("metrics", {}).get(metric_name)

#             if not metric_data:
#                 continue

#             score = metric_data.get("score")

#             if isinstance(score, (int, float)):
#                 scores.append(score)

#         summary[metric_name] = {
#             "average": (
#                 round(sum(scores) / len(scores), 4)
#                 if scores else None
#             ),
#             "valid_scores": len(scores)
#         }

#     return summary


# # ---------------------------------------------------------
# # COMPARE BASELINE VS HYBRID
# # ---------------------------------------------------------

# def generate_comparison(baseline_results, hybrid_results):

#     baseline_summary = calculate_averages(baseline_results)
#     hybrid_summary = calculate_averages(hybrid_results)

#     comparison = {}

#     for metric_name in baseline_summary:

#         baseline_score = baseline_summary[metric_name]["average"]
#         hybrid_score = hybrid_summary[metric_name]["average"]

#         if baseline_score is not None and hybrid_score is not None:
#             difference = round(hybrid_score - baseline_score, 4)
#         else:
#             difference = None

#         comparison[metric_name] = {
#             "baseline": baseline_score,
#             "hybrid": hybrid_score,
#             "difference": difference,
#             "baseline_valid_scores": baseline_summary[metric_name]["valid_scores"],
#             "hybrid_valid_scores": hybrid_summary[metric_name]["valid_scores"]
#         }

#     report = {
#         "baseline": baseline_summary,
#         "hybrid": hybrid_summary,
#         "comparison": comparison
#     }

#     with COMPARISON_PATH.open("w", encoding="utf-8") as file:
#         json.dump(report, file, indent=4, ensure_ascii=False)

#     print("\n" + "=" * 75)
#     print("BASELINE VS HYBRID COMPARISON")
#     print("=" * 75)

#     print(
#         f"{'Metric':<25}"
#         f"{'Baseline':<13}"
#         f"{'Hybrid':<13}"
#         f"{'Difference':<13}"
#     )

#     print("-" * 75)

#     for name, values in comparison.items():

#         print(
#             f"{name:<25}"
#             f"{str(values['baseline']):<13}"
#             f"{str(values['hybrid']):<13}"
#             f"{str(values['difference']):<13}"
#         )

#     print("-" * 75)
#     print(f"Comparison saved to: {COMPARISON_PATH}")


# # ---------------------------------------------------------
# # MAIN
# # ---------------------------------------------------------

# def main():

#     RESULTS_DIR.mkdir(parents=True, exist_ok=True)

#     baseline_results = evaluate_pipeline(
#         "baseline",
#         PIPELINES["baseline"]["input"],
#         PIPELINES["baseline"]["output"]
#     )

#     hybrid_results = evaluate_pipeline(
#         "hybrid",
#         PIPELINES["hybrid"]["input"],
#         PIPELINES["hybrid"]["output"]
#     )

#     generate_comparison(
#         baseline_results,
#         hybrid_results
#     )


# if __name__ == "__main__":
#     main()




import os
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

# Disable DeepEval telemetry before importing DeepEval.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

PIPELINES = {
    "baseline": {
        "input": RESULTS_DIR / "baseline_results.jsonl",
        "output": RESULTS_DIR / "baseline_metrics.jsonl"
    },

    "hybrid": {
        "input": RESULTS_DIR / "hybrid_results.jsonl",
        "output": RESULTS_DIR / "hybrid_metrics.jsonl"
    }
}

COMPARISON_PATH = RESULTS_DIR / "metrics_comparison.json"


# ---------------------------------------------------------
# INITIAL EVALUATION CONFIGURATION
# ---------------------------------------------------------

# Start small to control Groq token consumption.
TEST_QUESTION_IDS = {
    "q001",
    "q002",
    "q003"
}

ACTIVE_METRICS = [
    "contextual_precision",
    "contextual_recall",
    "faithfulness"
]

# Delay between metric evaluations.
METRIC_DELAY = 5


# ---------------------------------------------------------
# DEEPEVAL IMPORTS
# ---------------------------------------------------------

from deepeval.test_case import LLMTestCase

from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric
)

from evaluation.judge import judge


# ---------------------------------------------------------
# JSONL UTILITIES
# ---------------------------------------------------------

def load_jsonl(path):

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                )

    return records


def save_jsonl(path, records):

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


# ---------------------------------------------------------
# CREATE DEEPEVAL TEST CASE
# ---------------------------------------------------------

def create_test_case(record):

    return LLMTestCase(
        input=record["input"],
        actual_output=record["actual_output"],
        expected_output=record["expected_output"],
        retrieval_context=record["retrieval_context"]
    )


# ---------------------------------------------------------
# INITIALIZE METRICS
# ---------------------------------------------------------

def create_metrics():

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

        "faithfulness": FaithfulnessMetric(
            threshold=None,
            model=judge,
            include_reason=True,
            async_mode=False
        )
    }


# ---------------------------------------------------------
# EVALUATE ONE PIPELINE
# ---------------------------------------------------------

def evaluate_pipeline(
    pipeline_name,
    input_path,
    output_path
):

    records = load_jsonl(input_path)

    # Select identical test questions for both pipelines.
    records = [
        record for record in records
        if record["id"] in TEST_QUESTION_IDS
    ]

    if not records:
        raise ValueError(
            f"No selected test records found for {pipeline_name}."
        )

    # Load previous evaluations for resume support.
    existing_records = {}

    if output_path.exists():

        for result in load_jsonl(output_path):
            existing_records[result["id"]] = result

    print("\n" + "=" * 65)
    print(f"EVALUATING {pipeline_name.upper()}")
    print(f"Selected questions: {len(records)}")
    print("=" * 65)

    for index, record in enumerate(records, start=1):

        question_id = record["id"]

        print(
            f"\n[{pipeline_name}] "
            f"{index}/{len(records)} - {question_id}"
        )

        # Retrieve existing scores if evaluation was interrupted.
        previous = existing_records.get(question_id, {})

        metric_results = previous.get("metrics", {})

        test_case = create_test_case(record)

        metrics = create_metrics()

        # Reference-based metrics are skipped for unanswerable cases.
        if record.get("answerable", True):

            metric_names = ACTIVE_METRICS

        else:

            metric_names = [
                "faithfulness"
            ]

        for metric_name in metric_names:

            previous_result = metric_results.get(metric_name, {})

            previous_score = previous_result.get("score")

            # Skip successfully evaluated metrics.
            if previous_score is not None:

                print(
                    f"{metric_name}: already completed "
                    f"({previous_score})"
                )

                continue

            print(f"\nRunning {metric_name}...")

            try:

                metric = metrics[metric_name]

                metric.measure(test_case)

                metric_results[metric_name] = {
                    "score": metric.score,
                    "reason": metric.reason
                }

                print(f"Score: {metric.score}")
                print(f"Reason: {metric.reason}")

            except Exception as error:

                metric_results[metric_name] = {
                    "score": None,
                    "reason": str(error)
                }

                print(f"FAILED: {metric_name}")
                print(error)

            # Save after every metric to prevent data loss.
            result = {
                "id": question_id,
                "meeting_id": record["meeting_id"],
                "answerable": record.get("answerable", True),
                "metrics": metric_results
            }

            existing_records[question_id] = result

            save_jsonl(
                output_path,
                list(existing_records.values())
            )

            time.sleep(METRIC_DELAY)

        # Preserve the question even if some metrics failed.
        result = {
            "id": question_id,
            "meeting_id": record["meeting_id"],
            "answerable": record.get("answerable", True),
            "metrics": metric_results
        }

        existing_records[question_id] = result

        save_jsonl(
            output_path,
            list(existing_records.values())
        )

    results = [
        existing_records[record["id"]]
        for record in records
        if record["id"] in existing_records
    ]

    successful_metrics = sum(
        1
        for record in results
        for metric in ACTIVE_METRICS
        if record.get("metrics", {}).get(metric, {}).get("score") is not None
    )

    print("\n" + "=" * 65)
    print(f"{pipeline_name.upper()} EVALUATION COMPLETED")
    print(f"Questions: {len(results)}")
    print(f"Successful metric scores: {successful_metrics}")
    print(f"Saved to: {output_path}")
    print("=" * 65)

    return results


# ---------------------------------------------------------
# CALCULATE COMPARISON ON MATCHING QUESTIONS
# ---------------------------------------------------------

def generate_comparison(baseline_results, hybrid_results):

    baseline_map = {
        record["id"]: record
        for record in baseline_results
    }

    hybrid_map = {
        record["id"]: record
        for record in hybrid_results
    }

    common_ids = sorted(
        set(baseline_map.keys()) & set(hybrid_map.keys())
    )

    comparison = {}

    print("\n" + "=" * 80)
    print("BASELINE VS HYBRID COMPARISON")
    print("=" * 80)

    print(
        f"{'Metric':<25}"
        f"{'Baseline':<13}"
        f"{'Hybrid':<13}"
        f"{'Difference':<13}"
    )

    print("-" * 80)

    for metric_name in ACTIVE_METRICS:

        baseline_scores = []
        hybrid_scores = []
        matched_ids = []

        # Only compare questions with valid scores in BOTH pipelines.
        for question_id in common_ids:

            baseline_score = (
                baseline_map[question_id]
                .get("metrics", {})
                .get(metric_name, {})
                .get("score")
            )

            hybrid_score = (
                hybrid_map[question_id]
                .get("metrics", {})
                .get(metric_name, {})
                .get("score")
            )

            if (
                isinstance(baseline_score, (int, float))
                and isinstance(hybrid_score, (int, float))
            ):

                baseline_scores.append(baseline_score)
                hybrid_scores.append(hybrid_score)

                matched_ids.append(question_id)

        if matched_ids:

            baseline_average = sum(baseline_scores) / len(baseline_scores)

            hybrid_average = sum(hybrid_scores) / len(hybrid_scores)

            difference = hybrid_average - baseline_average

            baseline_average = round(baseline_average, 4)
            hybrid_average = round(hybrid_average, 4)
            difference = round(difference, 4)

        else:

            baseline_average = None
            hybrid_average = None
            difference = None

        comparison[metric_name] = {
            "baseline_average": baseline_average,
            "hybrid_average": hybrid_average,
            "difference": difference,
            "common_valid_questions": matched_ids,
            "valid_question_count": len(matched_ids)
        }

        print(
            f"{metric_name:<25}"
            f"{str(baseline_average):<13}"
            f"{str(hybrid_average):<13}"
            f"{str(difference):<13}"
        )

    print("-" * 80)

    report = {
        "evaluated_question_ids": common_ids,
        "comparison": comparison
    }

    with COMPARISON_PATH.open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nComparison saved to: {COMPARISON_PATH}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Evaluate dense retrieval baseline.
    baseline_results = evaluate_pipeline(
        pipeline_name="baseline",
        input_path=PIPELINES["baseline"]["input"],
        output_path=PIPELINES["baseline"]["output"]
    )

    # Evaluate hybrid retrieval.
    hybrid_results = evaluate_pipeline(
        pipeline_name="hybrid",
        input_path=PIPELINES["hybrid"]["input"],
        output_path=PIPELINES["hybrid"]["output"]
    )

    # Compare only matching questions with valid scores.
    generate_comparison(
        baseline_results,
        hybrid_results
    )


if __name__ == "__main__":
    main()
