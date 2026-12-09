
import os
import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from dotenv import load_dotenv
load_dotenv()

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)
from deepeval.test_case import LLMTestCase
from evaluation.judge import judge


RESULTS_DIR = ROOT / "evaluation" / "results"
DATASET_PATH = ROOT / "evaluation" / "dataset" / "golden_dataset.jsonl"

CACHE_PATH = RESULTS_DIR / "metric_scores.jsonl"
REPORT_PATH = RESULTS_DIR / "comparison_report.md"

SYSTEMS = {
    "Baseline": "baseline_results.jsonl",
    "Hybrid Search": "hybrid_results.jsonl",
    "Contextual + Hybrid": "contextual_results.jsonl",
}

METRIC_NAMES = [
    "answer_relevancy",
    "faithfulness",
    "contextual_precision",
    "contextual_recall",
    "contextual_relevancy",
]

DELAY_SECONDS = 8


def load_jsonl(path):
    records = {}

    if not path.exists():
        return records

    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                records[record["id"]] = record

    return records


def load_dataset():
    with open(DATASET_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_metric_cache():
    cache = {}

    if not CACHE_PATH.exists():
        return cache

    with open(CACHE_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            item = json.loads(line)

            # Only successful evaluations count as completed.
            if "score" in item and "error" not in item:
                key = (
                    item["system"],
                    item["id"],
                    item["metric"],
                )
                cache[key] = item

    return cache


def create_metric(name):
    metric_classes = {
        "answer_relevancy": AnswerRelevancyMetric,
        "faithfulness": FaithfulnessMetric,
        "contextual_precision": ContextualPrecisionMetric,
        "contextual_recall": ContextualRecallMetric,
        "contextual_relevancy": ContextualRelevancyMetric,
    }

    return metric_classes[name](
        model=judge,
        async_mode=False,
        include_reason=True,
    )


def is_rate_limit(error):
    message = str(error).lower()
    return (
        "429" in message
        or "rate limit" in message
        or "rate_limit" in message
        or "tokens per day" in message
    )


def clean(value):
    if value is None or value == "":
        return "Not available"

    return (
        str(value)
        .replace("|", "\\|")
        .replace("\n", " ")
        .replace("\r", "")
    )


def evaluate_metrics(dataset, systems):
    cache = load_metric_cache()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Previously completed metric evaluations: {len(cache)}")

    with open(CACHE_PATH, "a", encoding="utf-8") as output:
        for system_name, records in systems.items():
            for case in dataset:
                qid = case["id"]
                record = records.get(qid)

                if not record:
                    continue

                retrieval_context = record.get("retrieval_context", [])

                if not retrieval_context:
                    print(f"Skipping {system_name} {qid}: no retrieval context")
                    continue

                test_case = LLMTestCase(
                    input=record["input"],
                    actual_output=record["actual_output"],
                    expected_output=record["expected_output"],
                    retrieval_context=retrieval_context,
                )

                for metric_name in METRIC_NAMES:
                    key = (system_name, qid, metric_name)

                    if key in cache:
                        continue

                    print(f"\n{system_name} | {qid} | {metric_name}")

                    try:
                        metric = create_metric(metric_name)
                        metric.measure(test_case)

                        result = {
                            "system": system_name,
                            "id": qid,
                            "metric": metric_name,
                            "score": metric.score,
                            "reason": metric.reason,
                        }

                        cache[key] = result

                        output.write(json.dumps(result, ensure_ascii=False) + "\n")
                        output.flush()

                        print("Score:", metric.score)

                    except Exception as error:
                        print("Evaluation error:", error)

                        if is_rate_limit(error):
                            print("\nGroq rate limit detected.")
                            print("Stopping now. Successful scores are saved.")
                            return

                        error_result = {
                            "system": system_name,
                            "id": qid,
                            "metric": metric_name,
                            "error": str(error),
                        }

                        output.write(
                            json.dumps(error_result, ensure_ascii=False) + "\n"
                        )
                        output.flush()

                    time.sleep(DELAY_SECONDS)

    print("\nMetric evaluation finished.")


def generate_report(dataset, systems):
    cache = load_metric_cache()

    report = [
        "# ConvoInsight RAG Comparative Evaluation",
        "",
        "Systems: Baseline, Hybrid Search, Contextual + Hybrid",
        "",
        "Metrics: Answer Relevancy, Faithfulness, Contextual Precision, "
        "Contextual Recall, Contextual Relevancy",
        "",
        f"Total questions: {len(dataset)}",
        "",
        "Scores range from 0 to 1. N/A means not evaluated.",
        "",
    ]

    for index, case in enumerate(dataset, 1):
        qid = case["id"]

        report += [
            "---",
            "",
            f"## Query {index}: {qid}",
            "",
            f"**Question:** {clean(case['input'])}",
            "",
            f"**Expected Answer:** {clean(case['expected_output'])}",
            "",
            "| System | Generated Answer | Answer Relevancy | Faithfulness | Contextual Precision | Contextual Recall | Contextual Relevancy |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]

        for system_name, records in systems.items():
            record = records.get(qid)

            if not record:
                answer = "Not evaluated (missing result)"
            else:
                answer = clean(record.get("actual_output"))

            scores = []

            for metric_name in METRIC_NAMES:
                item = cache.get((system_name, qid, metric_name))
                score = item.get("score") if item else None

                scores.append(
                    f"{score:.3f}" if isinstance(score, (int, float))
                    else "Pending"
                )

            report.append(
                f"| {system_name} | {answer} | "
                + " | ".join(scores)
                + " |"
            )

        report.append("")

    report += [
        "---",
        "",
        "## Average Metric Scores",
        "",
        "| System | Answer Relevancy | Faithfulness | Contextual Precision | Contextual Recall | Contextual Relevancy |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for system_name in SYSTEMS:
        averages = []

        for metric_name in METRIC_NAMES:
            values = [
                item["score"]
                for (system, qid, metric), item in cache.items()
                if system == system_name
                and metric == metric_name
                and isinstance(item.get("score"), (int, float))
            ]

            averages.append(
                f"{sum(values) / len(values):.3f} ({len(values)})"
                if values else "N/A"
            )

        report.append(
            f"| {system_name} | " + " | ".join(averages) + " |"
        )

    report += [
        "",
        "**Note:** Averages use only successfully evaluated cases. "
        "The number in parentheses is the number of scores included. "
        "Compare systems on the same question IDs for a fair comparison.",
    ]

    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print("\nComparison report generated:")
    print(REPORT_PATH)


def main():
    dataset = load_dataset()

    systems = {
        name: load_jsonl(RESULTS_DIR / filename)
        for name, filename in SYSTEMS.items()
    }

    print("Available result counts:")
    for name, records in systems.items():
        print(f"{name}: {len(records)}/{len(dataset)}")

    # Uses existing answer files. No retrieval or answer generation here.
    evaluate_metrics(dataset, systems)

    # Always generate report, even if rate-limited.
    generate_report(dataset, systems)


if __name__ == "__main__":
    main()
