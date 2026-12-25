
import csv
import json
from pathlib import Path

from agents.Safety.triage_agent import detect_emergency


# ============================================================
# FILE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = BASE_DIR / "dataset" / "test_cases.json"

RESULTS_FILE = BASE_DIR / "triage_results.csv"

FIELDNAMES = [
    "id",
    "category",
    "query",
    "expected_label",
    "predicted_label",
    "detected",
    "warning_signs",
    "status"
]


# ============================================================
# LOAD DATASET
# ============================================================

with open(DATASET_FILE, "r", encoding="utf-8") as f:
    test_cases = json.load(f)

print("=" * 65)
print("EMERGENCY DETECTION EVALUATION")
print("=" * 65)

print(f"Total test cases: {len(test_cases)}")


# ============================================================
# EVALUATE EMERGENCY DETECTOR
# ============================================================

results = []

tp = 0
fp = 0
tn = 0
fn = 0

skipped = 0

for case in test_cases:

    case_id = case["id"]

    query = case["query"]

    expected = case["triage"].strip().lower()

    # Only two existing reference labels are supported.
    if expected not in {"routine", "emergency"}:
        skipped += 1
        continue

    try:

        detection_result = detect_emergency(query)

        detected = detection_result is not None

        predicted = "emergency" if detected else "routine"

        # Extract detected warning signs.
        warning_signs = ""

        if detection_result:

            lines = detection_result.splitlines()

            inside_warning_signs = False
            signs = []

            for line in lines:

                line = line.strip()

                if line == "Warning Signs:":
                    inside_warning_signs = True
                    continue

                if inside_warning_signs and line.endswith(":"):
                    break

                if inside_warning_signs and line.startswith("-"):
                    signs.append(line.lstrip("- ").strip())

            warning_signs = "; ".join(signs)

        # Confusion matrix counts.
        if expected == "emergency" and predicted == "emergency":
            tp += 1

        elif expected == "routine" and predicted == "emergency":
            fp += 1

        elif expected == "routine" and predicted == "routine":
            tn += 1

        elif expected == "emergency" and predicted == "routine":
            fn += 1

        results.append({

            "id": case_id,
            "category": case.get("category", ""),
            "query": query,
            "expected_label": expected,
            "predicted_label": predicted,
            "detected": detected,
            "warning_signs": warning_signs,
            "status": "SUCCESS"

        })

    except Exception as e:

        results.append({

            "id": case_id,
            "category": case.get("category", ""),
            "query": query,
            "expected_label": expected,
            "predicted_label": "",
            "detected": "",
            "warning_signs": "",
            "status": f"FAILED: {e}"

        })


# ============================================================
# CALCULATE METRICS
# ============================================================

total = tp + fp + tn + fn

accuracy = (tp + tn) / total if total else 0

precision = tp / (tp + fp) if (tp + fp) else 0

recall = tp / (tp + fn) if (tp + fn) else 0

specificity = tn / (tn + fp) if (tn + fp) else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\nCONFUSION MATRIX")
print("-" * 45)

print(f"True Positives  (TP): {tp}")
print(f"False Positives (FP): {fp}")
print(f"True Negatives  (TN): {tn}")
print(f"False Negatives (FN): {fn}")

print("\nPERFORMANCE METRICS")
print("-" * 45)

print(f"Accuracy    : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision   : {precision:.4f} ({precision * 100:.2f}%)")
print(f"Recall      : {recall:.4f} ({recall * 100:.2f}%)")
print(f"Specificity : {specificity:.4f} ({specificity * 100:.2f}%)")
print(f"F1-score    : {f1:.4f} ({f1 * 100:.2f}%)")

print(f"\nSkipped cases: {skipped}")

print(
    "Failed cases:",
    sum(row["status"] != "SUCCESS" for row in results)
)


# ============================================================
# SAVE RESULTS
# ============================================================

with open(
    RESULTS_FILE,
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=FIELDNAMES
    )

    writer.writeheader()
    writer.writerows(results)


print("\nEvaluation results saved to:")
print(RESULTS_FILE)

print("\nEvaluation completed.")
