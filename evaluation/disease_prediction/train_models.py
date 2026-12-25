
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "Training.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

RANDOM_STATE = 42
FOLDS = 5

print("=" * 65)
print("AGENTIC AI MEDICAL PROJECT - ML MODEL TRAINING")
print("=" * 65)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

# Remove unwanted CSV index columns
df = df.loc[
    :, ~df.columns.str.startswith("Unnamed")
]

if "prognosis" not in df.columns:
    raise ValueError("Disease target column 'prognosis' not found.")

df = df.dropna(subset=["prognosis"])

X = df.drop(columns=["prognosis"])
y = df["prognosis"].astype(str).str.strip()

# Ensure features are numeric
X = X.apply(pd.to_numeric, errors="raise")

# Remove constant feature columns
X = X.loc[:, X.nunique() > 1]

print("\nOriginal records:", len(df))
print("Original features:", X.shape[1])
print("Disease classes:", y.nunique())

# --------------------------------------------------
# 3. REMOVE DUPLICATE SYMPTOM PATTERNS
# --------------------------------------------------

combined = X.copy()
combined["prognosis"] = y.values

before = len(combined)

# Same symptom pattern with different labels is invalid
conflict_counts = (
    combined.groupby(list(X.columns), dropna=False)["prognosis"]
    .nunique()
)

if (conflict_counts > 1).any():
    raise ValueError(
        "Conflicting disease labels found for identical symptom patterns."
    )

combined = combined.drop_duplicates(
    subset=list(X.columns),
    keep="first"
).reset_index(drop=True)

X = combined.drop(columns=["prognosis"])
y = combined["prognosis"]

print("\nDuplicate records removed:", before - len(combined))
print("Unique symptom patterns:", len(combined))
print("Remaining disease classes:", y.nunique())

class_counts = y.value_counts()

print("\nMinimum patterns per disease:", class_counts.min())

if class_counts.min() < FOLDS:
    raise ValueError(
        "Not enough unique patterns per class for 5-fold CV."
    )

# --------------------------------------------------
# 4. DEFINE MACHINE LEARNING MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced"
        ))
    ])
}

# --------------------------------------------------
# 5. STRATIFIED CROSS VALIDATION
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision_macro",
    "recall": "recall_macro",
    "f1": "f1_macro"
}

results = []
trained_models = {}

print("\nStarting 5-fold cross-validation...\n")

for name, model in models.items():

    print("-" * 50)
    print("Training:", name)

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        error_score="raise"
    )

    results.append({
        "Model": name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1 Score": scores["test_f1"].mean(),
        "Accuracy Std": scores["test_accuracy"].std(),
        "F1 Std": scores["test_f1"].std()
    })

    trained_models[name] = model

    print(
        "Accuracy:",
        round(scores["test_accuracy"].mean() * 100, 2), "%"
    )

    print(
        "Macro F1:",
        round(scores["test_f1"].mean() * 100, 2), "%"
    )

# --------------------------------------------------
# 6. COMPARE MODELS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 65)
print("MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(RESULT_DIR, "model_comparison.csv"),
    index=False
)

# Select using macro F1
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

print("\nBest model:", best_name)

# --------------------------------------------------
# 7. CROSS-VALIDATED PREDICTIONS
# --------------------------------------------------

predictions = cross_val_predict(
    best_model,
    X,
    y,
    cv=cv,
    n_jobs=-1
)

print("\nCROSS-VALIDATED PERFORMANCE")
print("-" * 50)

print("Accuracy:", round(accuracy_score(y, predictions) * 100, 2), "%")

print(
    "Precision:",
    round(precision_score(y, predictions, average="macro", zero_division=0) * 100, 2),
    "%"
)

print(
    "Recall:",
    round(recall_score(y, predictions, average="macro", zero_division=0) * 100, 2),
    "%"
)

print(
    "F1 Score:",
    round(f1_score(y, predictions, average="macro", zero_division=0) * 100, 2),
    "%"
)

report = classification_report(
    y,
    predictions,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    os.path.join(RESULT_DIR, "classification_report.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

# --------------------------------------------------
# 8. CONFUSION MATRIX
# --------------------------------------------------

labels = sorted(y.unique())

cm = confusion_matrix(
    y,
    predictions,
    labels=labels
)

fig, ax = plt.subplots(figsize=(20, 18))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(
    ax=ax,
    xticks_rotation=90,
    colorbar=False,
    cmap="Blues"
)

plt.title("Cross-Validated Disease Classification")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "confusion_matrix.png"),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 9. SAVE FINAL MODEL
# --------------------------------------------------

best_model.fit(X, y)

model_path = os.path.join(
    MODEL_DIR,
    "best_model.pkl"
)

joblib.dump(best_model, model_path)

# Save exact feature order
metadata = {
    "model_name": best_name,
    "features": X.columns.tolist(),
    "classes": labels,
    "training_patterns": len(X),
    "cross_validation_folds": FOLDS,
    "selection_metric": "Macro F1"
}

with open(
    os.path.join(MODEL_DIR, "model_metadata.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=4)

print("\n" + "=" * 65)
print("MODEL TRAINING COMPLETED")
print("=" * 65)

print("Best model:", best_name)
print("Model saved:", model_path)
print("Results saved:", RESULT_DIR)
print("Confusion matrix saved.")
print("Classification report saved.")
