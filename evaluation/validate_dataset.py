
import json
from pathlib import Path

# Resolve paths relative to this Python file,
# not the terminal's current working directory.
BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "golden_dataset.jsonl"
TRANSCRIPTS_DIR = BASE_DIR / "dataset" / "transcripts"

# Fields that every test case must contain.
REQUIRED_FIELDS = {
    "id",
    "meeting_id",
    "input",
    "expected_output",
    "expected_context",
    "answerable",
    "category"
}

# Allowed question categories.
VALID_CATEGORIES = {
    "factual",
    "multi_hop",
    "unanswerable"
}


def validate_dataset():

    # Check whether the dataset file exists.
    if not DATASET_PATH.exists():
        print(f"ERROR: Dataset not found: {DATASET_PATH}")
        return

    seen_ids = set()
    errors = []
    total_cases = 0

    # Read JSONL one line at a time.
    with DATASET_PATH.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            # Ignore blank lines.
            if not line.strip():
                continue

            total_cases += 1

            # Check whether this line contains valid JSON.
            try:
                case = json.loads(line)
            except json.JSONDecodeError as error:
                errors.append(
                    f"Line {line_number}: Invalid JSON - {error}"
                )
                continue

            # Every test case must be a JSON object.
            if not isinstance(case, dict):
                errors.append(
                    f"Line {line_number}: Expected a JSON object."
                )
                continue

            # Check for missing required fields.
            missing_fields = REQUIRED_FIELDS - set(case.keys())

            if missing_fields:
                errors.append(
                    f"Line {line_number}: Missing fields: "
                    f"{sorted(missing_fields)}"
                )
                continue

            # Check that the test case ID is unique.
            case_id = case["id"]

            if not isinstance(case_id, str) or not case_id.strip():
                errors.append(
                    f"Line {line_number}: Invalid test case ID."
                )
            elif case_id in seen_ids:
                errors.append(
                    f"Line {line_number}: Duplicate ID: {case_id}"
                )
            else:
                seen_ids.add(case_id)

            # Check required text fields.
            for field in [
                "meeting_id",
                "input",
                "expected_output"
            ]:
                if not isinstance(case[field], str) or not case[field].strip():
                    errors.append(
                        f"Line {line_number}: {field} must be non-empty text."
                    )

            # Check expected_context is a list of strings.
            context = case["expected_context"]

            if (
                not isinstance(context, list)
                or not all(
                    isinstance(item, str) and item.strip()
                    for item in context
                )
            ):
                errors.append(
                    f"Line {line_number}: expected_context "
                    "must be a list of non-empty strings."
                )

            # Check answerable is a Boolean.
            if not isinstance(case["answerable"], bool):
                errors.append(
                    f"Line {line_number}: answerable must be true or false."
                )

            # Check category.
            if case["category"] not in VALID_CATEGORIES:
                errors.append(
                    f"Line {line_number}: Invalid category: "
                    f"{case['category']}"
                )

            # Check that the corresponding transcript exists.
            meeting_id = case["meeting_id"]

            if isinstance(meeting_id, str) and meeting_id.strip():
                transcript_path = (
                    TRANSCRIPTS_DIR / f"{meeting_id}.txt"
                )

                if not transcript_path.exists():
                    errors.append(
                        f"Line {line_number}: Transcript not found "
                        f"for {meeting_id}"
                    )

            # Check consistency between answerability and context.
            if isinstance(case["answerable"], bool):
                if case["answerable"] and (
                    not isinstance(context, list) or not context
                ):
                    errors.append(
                        f"Line {line_number}: Answerable questions "
                        "must have supporting context."
                    )

                if not case["answerable"] and context != []:
                    errors.append(
                        f"Line {line_number}: Unanswerable questions "
                        "should have an empty expected_context."
                    )

    # Print the validation report.
    print("\n========== DATASET VALIDATION ==========")
    print(f"Total test cases: {total_cases}")
    print(f"Unique IDs: {len(seen_ids)}")
    print(f"Errors found: {len(errors)}")

    if errors:
        print("\nValidation FAILED.")

        for error in errors:
            print(f"- {error}")
    else:
        print("\nValidation PASSED.")
        print("Dataset structure is valid.")

    print("========================================")


if __name__ == "__main__":
    validate_dataset()
