
import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "evaluation" / "results"
DATASET_PATH = ROOT / "evaluation" / "dataset" / "golden_dataset.jsonl"
REPORT_PATH = RESULTS_DIR / "comparison_report.md"

FILES = {
    "Baseline": "baseline_results.jsonl",
    "Hybrid Search": "hybrid_results.jsonl",
    "Contextual + Hybrid": "contextual_results.jsonl",
}


def load_jsonl(path):
    records = {}

    if not path.exists():
        print(f"Missing file: {path}")
        return records

    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                records[item["id"]] = item

    return records


def tokenize(text):
    return re.findall(r"\b[a-z0-9]+\b", str(text).lower())


def calculate_overlap(expected, retrieved):
    expected_tokens = Counter(tokenize(expected))
    retrieved_tokens = Counter(tokenize(retrieved))

    if not expected_tokens or not retrieved_tokens:
        return 0.0, 0.0, 0.0

    common = sum((expected_tokens & retrieved_tokens).values())

    precision = common / sum(retrieved_tokens.values())
    recall = common / sum(expected_tokens.values())

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return precision, recall, f1


def calculate_retrieval_metrics(expected_context, retrieved_context):
    if not expected_context or not retrieved_context:
        return None

    chunk_scores = []

    for chunk in retrieved_context:
        best_score = max(
            (calculate_overlap(expected, chunk)[2]
             for expected in expected_context),
            default=0.0
        )
        chunk_scores.append(best_score)

    threshold = 0.20
    relevant = [score >= threshold for score in chunk_scores]

    precision = sum(relevant) / len(relevant)

    expected_text = " ".join(expected_context)
    retrieved_text = " ".join(retrieved_context)

    _, recall, _ = calculate_overlap(expected_text, retrieved_text)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    mrr = next(
        (1 / rank for rank, value in enumerate(relevant, 1) if value),
        0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hit_rate": float(any(relevant)),
        "mrr": mrr,
    }


def clean(value):
    if not value:
        return "N/A"

    return (
        str(value)
        .replace("|", "\\|")
        .replace("\n", " ")
        .replace("\r", "")
    )


def main():
    print("Loading datasets...")

    dataset = load_jsonl(DATASET_PATH)

    systems = {
        name: load_jsonl(RESULTS_DIR / filename)
        for name, filename in FILES.items()
    }

    print("\nAvailable results:")
    for name, records in systems.items():
        print(f"{name}: {len(records)}/{len(dataset)}")

    report = [
        "# ConvoInsight RAG Comparison",
        "",
        "Metrics: Precision@5, Recall@5, F1@5, Hit Rate@5, MRR@5",
        "",
        "These are lexical-overlap retrieval proxies, not DeepEval scores.",
        "Relevance threshold: lexical F1 >= 0.20.",
        "",
    ]

    all_scores = {name: [] for name in systems}

    for index, case in enumerate(dataset.values(), 1):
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
            "| System | Generated Answer | Precision@5 | Recall@5 | F1@5 | Hit Rate@5 | MRR@5 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]

        for name, records in systems.items():
            record = records.get(qid)

            if not record:
                report.append(
                    f"| {name} | Not evaluated | N/A | N/A | N/A | N/A | N/A |"
                )
                continue

            metrics = calculate_retrieval_metrics(
                case.get("expected_context", []),
                record.get("retrieval_context", [])
            )

            if metrics is None:
                report.append(
                    f"| {name} | {clean(record.get('actual_output'))} "
                    "| N/A | N/A | N/A | N/A | N/A |"
                )
                continue

            all_scores[name].append(metrics)

            report.append(
                f"| {name} | {clean(record.get('actual_output'))} "
                f"| {metrics['precision']:.3f} "
                f"| {metrics['recall']:.3f} "
                f"| {metrics['f1']:.3f} "
                f"| {metrics['hit_rate']:.3f} "
                f"| {metrics['mrr']:.3f} |"
            )

        report.append("")

    report += [
        "---",
        "",
        "## Overall Average Retrieval Metrics",
        "",
        "| System | Queries Scored | Precision@5 | Recall@5 | F1@5 | Hit Rate@5 | MRR@5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for name, scores in all_scores.items():
        if not scores:
            report.append(f"| {name} | 0 | N/A | N/A | N/A | N/A | N/A |")
            continue

        averages = {
            key: sum(item[key] for item in scores) / len(scores)
            for key in scores[0]
        }

        report.append(
            f"| {name} | {len(scores)} "
            f"| {averages['precision']:.3f} "
            f"| {averages['recall']:.3f} "
            f"| {averages['f1']:.3f} "
            f"| {averages['hit_rate']:.3f} "
            f"| {averages['mrr']:.3f} |"
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print("\nComparison completed.")
    print(f"Report: {REPORT_PATH}")

    print("\nOverall metrics:")
    print("\n".join(report[-len(all_scores)-1:]))


if __name__ == "__main__":
    main()
