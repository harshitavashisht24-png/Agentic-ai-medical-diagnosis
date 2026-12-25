
import csv
import re
from pathlib import Path
from collections import defaultdict


# ============================================================
# FILE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "symptom_test_results.csv"

SUMMARY_FILE = BASE_DIR / "metrics_summary.csv"
CATEGORY_FILE = BASE_DIR / "category_metrics.csv"
DETAIL_FILE = BASE_DIR / "case_metrics.csv"
UNSCORED_FILE = BASE_DIR / "unscored_cases.csv"


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_symptom(symptom):

    symptom = symptom.lower().strip()
    symptom = re.sub(r"^[\s\-•*]+", "", symptom)
    symptom = re.sub(r"[^\w\s]", "", symptom)
    symptom = re.sub(r"\s+", " ", symptom)

    return symptom.strip()


# ============================================================
# EXTRACT PREDICTED SYMPTOMS
# ============================================================

def extract_agent_symptoms(output):

    symptoms = []
    inside_symptoms = False

    for line in output.splitlines():

        line = line.strip()

        clean_line = re.sub(r"[*_#`]", "", line).strip()
        heading = clean_line.rstrip(":").strip().lower()

        if heading in {"symptoms", "symptoms identified"}:
            inside_symptoms = True
            continue

        if inside_symptoms and heading in {
            "duration",
            "severity",
            "other information",
            "analysis",
            "recommendation",
            "triage level"
        }:
            break

        if inside_symptoms and re.match(r"^[-•*]\s+", line):

            symptom = normalize_symptom(line)

            if symptom:
                symptoms.append(symptom)

    return set(symptoms)


# ============================================================
# EXPECTED SYMPTOMS
# ============================================================

def extract_expected_symptoms(expected):

    if not expected or not expected.strip():
        return set()

    return {
        normalize_symptom(item)
        for item in expected.split(",")
        if item.strip()
    }


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_scores(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return precision, recall, f1


# ============================================================
# LOAD RESULTS
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:

    results = list(csv.DictReader(file))


successful = [
    row for row in results
    if row["status"] == "SUCCESS"
]

failed = [
    row for row in results
    if row["status"] == "FAILED"
]

pending = [
    row for row in results
    if row["status"] == "PENDING"
]

if not successful:
    raise ValueError("No successful evaluation cases found.")


# ============================================================
# INITIALIZE COUNTERS
# ============================================================

total_tp = 0
total_fp = 0
total_fn = 0

exact_matches = 0
scored_cases = 0
unscored_cases = []

category_data = defaultdict(lambda: {
    "cases": 0,
    "scored": 0,
    "unscored": 0,
    "tp": 0,
    "fp": 0,
    "fn": 0,
    "exact": 0
})

case_details = []


# ============================================================
# PROCESS CASES
# ============================================================

for row in successful:

    case_id = row["id"]
    category = row["category"]

    expected = extract_expected_symptoms(
        row["expected_symptoms"]
    )

    predicted = extract_agent_symptoms(
        row["agent_output"]
    )

    category_data[category]["cases"] += 1

    # Empty gold annotations cannot establish
    # symptom-extraction precision or recall.

    if not expected:

        category_data[category]["unscored"] += 1

        unscored_cases.append({
            "id": case_id,
            "category": category,
            "expected_symptoms": "",
            "predicted_symptoms": ", ".join(sorted(predicted)),
            "predicted_symptom_count": len(predicted),
            "reason": "Empty gold symptom annotation"
        })

        continue

    # Eligible symptom evaluation

    tp = len(expected & predicted)
    fp = len(predicted - expected)
    fn = len(expected - predicted)

    precision, recall, f1 = calculate_scores(
        tp, fp, fn
    )

    exact_match = expected == predicted

    scored_cases += 1

    if exact_match:
        exact_matches += 1

    total_tp += tp
    total_fp += fp
    total_fn += fn

    data = category_data[category]

    data["scored"] += 1
    data["tp"] += tp
    data["fp"] += fp
    data["fn"] += fn

    if exact_match:
        data["exact"] += 1

    case_details.append({

        "id": case_id,
        "category": category,
        "expected_symptoms": ", ".join(sorted(expected)),
        "predicted_symptoms": ", ".join(sorted(predicted)),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "exact_match": exact_match

    })


# ============================================================
# OVERALL METRICS
# ============================================================

precision, recall, f1 = calculate_scores(
    total_tp, total_fp, total_fn
)

exact_match_rate = (
    exact_matches / scored_cases
    if scored_cases else 0
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = [
    ["Total dataset result rows", len(results)],
    ["Successful executions", len(successful)],
    ["Failed executions", len(failed)],
    ["Pending executions", len(pending)],
    ["Scored symptom cases", scored_cases],
    ["Unscored empty-gold cases", len(unscored_cases)],
    ["True Positives", total_tp],
    ["False Positives", total_fp],
    ["False Negatives", total_fn],
    ["Precision", round(precision, 4)],
    ["Recall", round(recall, 4)],
    ["F1-score", round(f1, 4)],
    ["Exact-match rate", round(exact_match_rate, 4)]
]

with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8",
    newline=""
) as file:

    writer = csv.writer(file)
    writer.writerow(["Metric", "Value"])
    writer.writerows(summary)


# ============================================================
# SAVE CATEGORY METRICS
# ============================================================

fields = [
    "category",
    "total_cases",
    "scored_cases",
    "unscored_cases",
    "TP",
    "FP",
    "FN",
    "precision",
    "recall",
    "f1_score",
    "exact_match_rate"
]

with open(
    CATEGORY_FILE,
    "w",
    encoding="utf-8",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fields
    )

    writer.writeheader()

    for category, data in sorted(category_data.items()):

        if data["scored"]:

            p, r, score = calculate_scores(
                data["tp"],
                data["fp"],
                data["fn"]
            )

            exact_rate = data["exact"] / data["scored"]

        else:

            p = r = score = exact_rate = ""

        writer.writerow({

            "category": category,
            "total_cases": data["cases"],
            "scored_cases": data["scored"],
            "unscored_cases": data["unscored"],
            "TP": data["tp"],
            "FP": data["fp"],
            "FN": data["fn"],
            "precision": round(p, 4) if p != "" else "",
            "recall": round(r, 4) if r != "" else "",
            "f1_score": round(score, 4) if score != "" else "",
            "exact_match_rate": round(exact_rate, 4)
            if exact_rate != "" else ""

        })


# ============================================================
# SAVE CASE-WISE METRICS
# ============================================================

with open(
    DETAIL_FILE,
    "w",
    encoding="utf-8",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(case_details[0].keys())
    )

    writer.writeheader()
    writer.writerows(case_details)


# ============================================================
# SAVE UNSCORED CASES
# ============================================================

with open(
    UNSCORED_FILE,
    "w",
    encoding="utf-8",
    newline=""
) as file:

    fields = [
        "id",
        "category",
        "expected_symptoms",
        "predicted_symptoms",
        "predicted_symptom_count",
        "reason"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(unscored_cases)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("SYMPTOM EXTRACTION EVALUATION REPORT")
print("=" * 60)

print(f"Total result rows       : {len(results)}")
print(f"Successful executions  : {len(successful)}")
print(f"Failed executions      : {len(failed)}")
print(f"Pending executions     : {len(pending)}")
print(f"Scored cases           : {scored_cases}")
print(f"Unscored cases         : {len(unscored_cases)}")

print("\nCONFUSION COUNTS")
print("-" * 40)

print(f"True Positives  : {total_tp}")
print(f"False Positives : {total_fp}")
print(f"False Negatives : {total_fn}")

print("\nOVERALL METRICS")
print("-" * 40)

print(f"Precision        : {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall           : {recall:.4f} ({recall*100:.2f}%)")
print(f"F1-score         : {f1:.4f} ({f1*100:.2f}%)")
print(f"Exact-match rate : {exact_match_rate:.4f} ({exact_match_rate*100:.2f}%)")

print("\nCATEGORY-WISE PERFORMANCE")
print("-" * 60)

for category, data in sorted(category_data.items()):

    print(f"\n{category}")
    print(f"Total cases  : {data['cases']}")
    print(f"Scored cases : {data['scored']}")
    print(f"Unscored     : {data['unscored']}")

    if data["scored"]:

        p, r, score = calculate_scores(
            data["tp"],
            data["fp"],
            data["fn"]
        )

        print(f"Precision    : {p:.4f}")
        print(f"Recall       : {r:.4f}")
        print(f"F1-score     : {score:.4f}")

    else:
        print("Metrics      : N/A (no gold symptom annotations)")


print("\nGENERATED FILES")
print("-" * 40)
print(SUMMARY_FILE)
print(CATEGORY_FILE)
print(DETAIL_FILE)
print(UNSCORED_FILE)

print("\nEvaluation completed.")
print("=" * 60)
