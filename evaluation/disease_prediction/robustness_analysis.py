
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)

RANDOM_STATE = 42
FOLDS = 5
REPEATS = 10

print("=" * 70)
print("ROBUSTNESS ANALYSIS - DISEASE PREDICTION")
print("=" * 70)

# --------------------------------------------------
# 1. LOAD DATA AND METADATA
# --------------------------------------------------

df = pd.read_csv(BASE / "Training.csv")

df = df.loc[
    :, ~df.columns.astype(str).str.startswith("Unnamed")
]

df = df.dropna(subset=["prognosis"])

with open(
    BASE / "models" / "model_metadata.json",
    "r",
    encoding="utf-8"
) as f:
    metadata = json.load(f)

features = metadata["features"]

X = df[features].apply(pd.to_numeric, errors="raise")
y = df["prognosis"].astype(str).str.strip()

# Remove duplicate symptom patterns
combined = X.copy()
combined["prognosis"] = y.values

conflicts = (
    combined.groupby(features)["prognosis"].nunique()
)

if (conflicts > 1).any():
    raise ValueError("Conflicting labels found.")

combined = combined.drop_duplicates(
    subset=features
).reset_index(drop=True)

X = combined[features].astype(int)
y = combined["prognosis"]

print("Unique patterns:", len(X))
print("Features:", X.shape[1])
print("Disease classes:", y.nunique())

if list(X.columns) != features:
    raise ValueError("Feature order mismatch.")

# --------------------------------------------------
# 2. DEFINE MODEL
# --------------------------------------------------

# Same Random Forest configuration as train_models.py.
# Each fold gets a fresh model, fitted only on its
# training partition.

def create_model():
    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

# --------------------------------------------------
# 3. DEFINE NOISE GENERATION
# --------------------------------------------------

def remove_symptoms(row, percentage, rng):
    result = row.copy()

    active = np.flatnonzero(result == 1)

    count = int(np.floor(len(active) * percentage))

    if count > 0:
        selected = rng.choice(
            active,
            size=count,
            replace=False
        )
        result[selected] = 0

    return result


def add_symptoms(row, percentage, rng):
    result = row.copy()

    inactive = np.flatnonzero(result == 0)

    count = int(np.floor(len(inactive) * percentage))

    if count > 0:
        selected = rng.choice(
            inactive,
            size=count,
            replace=False
        )
        result[selected] = 1

    return result


def perturb(row, scenario, rng):
    if scenario == "Clean":
        return row.copy()

    if scenario == "Missing 20%":
        return remove_symptoms(row, 0.20, rng)

    if scenario == "Missing 40%":
        return remove_symptoms(row, 0.40, rng)

    if scenario == "Missing 60%":
        return remove_symptoms(row, 0.60, rng)

    if scenario == "Added 10%":
        return add_symptoms(row, 0.10, rng)

    if scenario == "Added 20%":
        return add_symptoms(row, 0.20, rng)

    if scenario == "Added 30%":
        return add_symptoms(row, 0.30, rng)

    if scenario == "Combined 20+10":
        result = remove_symptoms(row, 0.20, rng)
        return add_symptoms(result, 0.10, rng)

    if scenario == "Combined 40+20":
        result = remove_symptoms(row, 0.40, rng)
        return add_symptoms(result, 0.20, rng)

    raise ValueError("Unknown scenario: " + scenario)


# --------------------------------------------------
# 4. EVALUATION CONFIGURATION
# --------------------------------------------------

scenarios = [
    "Clean",
    "Missing 20%",
    "Missing 40%",
    "Missing 60%",
    "Added 10%",
    "Added 20%",
    "Added 30%",
    "Combined 20+10",
    "Combined 40+20"
]

# Repeated stratified CV provides repeated held-out
# predictions. This evaluates the same patterns
# multiple times across different fold partitions.

from sklearn.model_selection import RepeatedStratifiedKFold

cv = RepeatedStratifiedKFold(
    n_splits=FOLDS,
    n_repeats=REPEATS,
    random_state=RANDOM_STATE
)

detailed_results = []

print("\nStarting robustness experiments...")

# --------------------------------------------------
# 5. RUN EXPERIMENTS
# --------------------------------------------------

for split_number, (train_idx, test_idx) in enumerate(
    cv.split(X, y), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    model = create_model()
    model.fit(X_train, y_train)

    for scenario_number, scenario in enumerate(scenarios):

        rng = np.random.default_rng(
            RANDOM_STATE + split_number * 1000
            + scenario_number
        )

        if scenario == "Clean":
            X_eval = X_test.to_numpy().copy()
        else:
            X_eval = np.array([
                perturb(row, scenario, rng)
                for row in X_test.to_numpy()
            ])

       X_perturbed_df = pd.DataFrame(
    X_perturbed,
    columns=features,
    index=X_test.index
)

predictions = model.predict(X_perturbed_df)

        detailed_results.append({
            "Split": split_number,
            "Scenario": scenario,
            "Accuracy": accuracy_score(
                y_test, predictions
            ) * 100,
            "Precision": precision_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            ) * 100,
            "Recall": recall_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            ) * 100,
            "Macro F1": f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            ) * 100
        })

    if split_number % 10 == 0:
        print(
            f"Completed {split_number}/{FOLDS * REPEATS} splits"
        )

# --------------------------------------------------
# 6. SAVE DETAILED RESULTS
# --------------------------------------------------

detail_df = pd.DataFrame(detailed_results)

detail_path = RESULTS / "robustness_detailed_results.csv"
detail_df.to_csv(detail_path, index=False)

# --------------------------------------------------
# 7. SUMMARY
# --------------------------------------------------

summary = (
    detail_df.groupby("Scenario")
    .agg({
        "Accuracy": ["mean", "std"],
        "Precision": ["mean", "std"],
        "Recall": ["mean", "std"],
        "Macro F1": ["mean", "std"]
    })
)

summary.columns = [
    "_".join(col) for col in summary.columns
]

summary = summary.reset_index()

baseline = summary.loc[
    summary["Scenario"] == "Clean",
    "Macro F1_mean"
].iloc[0]

summary["F1 Degradation"] = (
    baseline - summary["Macro F1_mean"]
)

summary.to_csv(
    RESULTS / "robustness_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("ROBUSTNESS COMPARISON")
print("=" * 70)

print(summary.round(2).to_string(index=False))

# --------------------------------------------------
# 8. VISUALIZATION
# --------------------------------------------------

plt.figure(figsize=(13, 7))

plt.plot(
    summary["Scenario"],
    summary["Accuracy_mean"],
    marker="o",
    label="Accuracy"
)

plt.plot(
    summary["Scenario"],
    summary["Macro F1_mean"],
    marker="s",
    label="Macro F1"
)

plt.xticks(rotation=35, ha="right")
plt.ylabel("Performance (%)")
plt.xlabel("Noise Scenario")
plt.title("Disease Prediction Robustness Analysis")
plt.ylim(0, 105)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS / "robustness_analysis.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 9. GENERATE REPORT
# --------------------------------------------------

with open(
    RESULTS / "robustness_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("ROBUSTNESS ANALYSIS REPORT\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Unique patterns: {len(X)}\n")
    f.write(f"Features: {X.shape[1]}\n")
    f.write(f"Disease classes: {y.nunique()}\n")
    f.write(f"CV splits: {FOLDS * REPEATS}\n\n")

    f.write(summary.round(2).to_string(index=False))

    f.write(
        "\n\nNote: Results are based on simulated "
        "binary symptom perturbations and repeated "
        "cross-validation. They do not represent "
        "clinical validation or actual patient data."
    )

print("\n" + "=" * 70)
print("ROBUSTNESS ANALYSIS COMPLETED")
print("=" * 70)

print("Detailed results:", detail_path)
print("Comparison:", RESULTS / "robustness_comparison.csv")
print("Plot:", RESULTS / "robustness_analysis.png")
print("Report:", RESULTS / "robustness_report.txt")
