
import csv
import json
import time
from pathlib import Path

from agents.symptom_agent import analyze_symptoms


# ============================================================
# FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = BASE_DIR / "dataset" / "test_cases.json"
RESULTS_FILE = BASE_DIR / "symptom_test_results.csv"

FIELDNAMES = [
    "id",
    "category",
    "query",
    "expected_symptoms",
    "agent_output",
    "status",
    "response_time",
    "error"
]


# ============================================================
# LOAD DATASET
# ============================================================

with open(DATASET_FILE, "r", encoding="utf-8") as f:
    test_cases = json.load(f)

print("=" * 60)
print("SYMPTOM AGENT EVALUATION")
print(f"Total dataset cases: {len(test_cases)}")
print("=" * 60)


# ============================================================
# LOAD PREVIOUS RESULTS
# ============================================================

existing_results = {}

if RESULTS_FILE.exists():

    with open(
        RESULTS_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:
            existing_results[row["id"]] = row


# ============================================================
# PRESERVE RESULTS
# RESET ONLY RATE-LIMIT FAILURES
# ============================================================

results_by_id = {}

for case in test_cases:

    case_id = case["id"]

    if case_id in existing_results:

        old = existing_results[case_id]

        if old["status"] == "FAILED":

            error = old.get("error", "").lower()

            if (
                "429" in error
                or "rate_limit_exceeded" in error
                or "rate limit reached" in error
            ):

                old["status"] = "PENDING"
                old["error"] = ""
                old["agent_output"] = ""
                old["response_time"] = ""

        results_by_id[case_id] = old

    else:

        results_by_id[case_id] = {
            "id": case_id,
            "category": case["category"],
            "query": case["query"],
            "expected_symptoms": ", ".join(
                case.get("gold_symptoms") or []
            ),
            "agent_output": "",
            "status": "PENDING",
            "response_time": "",
            "error": ""
        }


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results():

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()

        for case in test_cases:
            writer.writerow(results_by_id[case["id"]])


# ============================================================
# RUN EVALUATION
# ============================================================

for index, case in enumerate(test_cases, start=1):

    case_id = case["id"]
    result = results_by_id[case_id]

    if result["status"] == "SUCCESS":

        print(f"Skipping {case_id}: Already successful")
        continue

    if result["status"] == "FAILED":

        print(f"Skipping {case_id}: Previous genuine failure")
        continue

    print(f"\nTesting case {index}: {case_id}")

    start_time = time.time()

    try:

        # Call the actual symptom analysis agent
        response = analyze_symptoms(case["query"])

        response_time = round(
            time.time() - start_time,
            2
        )

        # Agent returns a plain string
        result["agent_output"] = str(response)
        result["status"] = "SUCCESS"
        result["response_time"] = response_time
        result["error"] = ""

        print("Status: SUCCESS")
        print(f"Response time: {response_time} seconds")

    except Exception as e:

        error_message = str(e)

        response_time = round(
            time.time() - start_time,
            2
        )

        result["response_time"] = response_time
        result["error"] = error_message

        if (
            "429" in error_message
            or "rate_limit_exceeded" in error_message.lower()
            or "rate limit reached" in error_message.lower()
        ):

            result["status"] = "PENDING"

            print("\nGroq rate limit reached.")
            print("Stopping evaluation safely.")

            save_results()
            break

        else:

            result["status"] = "FAILED"

            print("Status: FAILED")
            print(f"Error: {error_message}")

    # Save after every test case
    save_results()


# ============================================================
# FINAL SUMMARY
# ============================================================

save_results()

successful = sum(
    1 for r in results_by_id.values()
    if r["status"] == "SUCCESS"
)

failed = sum(
    1 for r in results_by_id.values()
    if r["status"] == "FAILED"
)

pending = sum(
    1 for r in results_by_id.values()
    if r["status"] == "PENDING"
)

print("\n" + "=" * 60)
print("EVALUATION SUMMARY")
print("=" * 60)

print(f"Total cases: {len(test_cases)}")
print(f"Successful: {successful}")
print(f"Failed: {failed}")
print(f"Pending: {pending}")

print(f"\nResults saved: {RESULTS_FILE}")

print("=" * 60)
