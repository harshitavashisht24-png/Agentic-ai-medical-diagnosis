
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    cross_validate
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)

print("=" * 70)
print("NESTED CROSS-VALIDATION EVALUATION")
print("=" * 70)

# -------------------------------------------------
# 1. LOAD AND PREPARE DATASET
# -------------------------------------------------

df = pd.read_csv(BASE / "Training.csv")

df = df.loc[
    :, ~df.columns.astype(str).str.startswith("Unnamed")
]

df = df.dropna(subset=["prognosis"])

X = df.drop(columns=["prognosis"])
y = df["prognosis"].astype(str).str.strip()

X = X.apply(pd.to_numeric, errors="raise")
X = X.loc[:, X.nunique() > 1]

# Remove exact duplicate symptom patterns
combined = X.copy()
combined["prognosis"] = y.values

combined = combined.drop_duplicates(
    subset=list(X.columns)
).reset_index(drop=True)

X = combined.drop(columns=["prognosis"])
y = combined["prognosis"]

print("Unique patterns:", len(X))
print("Features:", X.shape[1])
print("Disease classes:", y.nunique())
print("Minimum samples per class:", y.value_counts().min())

if y.value_counts().min() < 3:
    raise ValueError(
        "Nested CV requires at least 3 patterns per class."
    )

# -------------------------------------------------
# 2. DEFINE MODELS AND HYPERPARAMETERS
# -------------------------------------------------

models = {
    "Logistic Regression": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                random_state=42
            ))
        ]),
        {
            "classifier__C": [0.1, 1.0, 10.0]
        }
    ),

    "Random Forest": (
        RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=1
        ),
        {
            "n_estimators": [200, 300],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5]
        }
    ),

    "SVM": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                class_weight="balanced"
            ))
        ]),
        {
            "classifier__C": [0.1, 1.0, 10.0],
            "classifier__gamma": ["scale", "auto"]
        }
    )
}

# -------------------------------------------------
# 3. DEFINE NESTED CROSS-VALIDATION
# -------------------------------------------------

outer_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

inner_cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision_macro",
    "recall": "recall_macro",
    "f1": "f1_macro"
}

# -------------------------------------------------
# 4. EVALUATE EACH MODEL
# -------------------------------------------------

all_results = []
fold_results = []

for model_name, (model, parameters) in models.items():

    print("\n" + "-" * 70)
    print("Evaluating:", model_name)
    print("-" * 70)

    search = GridSearchCV(
        estimator=model,
        param_grid=parameters,
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=-1,
        refit=True,
        error_score="raise"
    )

    scores = cross_validate(
        search,
        X,
        y,
        cv=outer_cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
        return_estimator=True
    )

    accuracy = scores["test_accuracy"] * 100
    precision = scores["test_precision"] * 100
    recall = scores["test_recall"] * 100
    f1 = scores["test_f1"] * 100

    print("Mean Accuracy:", round(accuracy.mean(), 2), "%")
    print("Mean Precision:", round(precision.mean(), 2), "%")
    print("Mean Recall:", round(recall.mean(), 2), "%")
    print("Mean Macro F1:", round(f1.mean(), 2), "%")
    print("F1 Standard Deviation:", round(f1.std(), 2))

    for fold_number in range(5):

        fold_results.append({
            "Model": model_name,
            "Fold": fold_number + 1,
            "Accuracy": accuracy[fold_number],
            "Precision": precision[fold_number],
            "Recall": recall[fold_number],
            "F1 Score": f1[fold_number],
            "Best Parameters": str(
                scores["estimator"][fold_number].best_params_
            )
        })

    all_results.append({
        "Model": model_name,
        "Accuracy Mean": accuracy.mean(),
        "Accuracy Std": accuracy.std(),
        "Precision Mean": precision.mean(),
        "Recall Mean": recall.mean(),
        "F1 Mean": f1.mean(),
        "F1 Std": f1.std()
    })

# -------------------------------------------------
# 5. SAVE RESULTS
# -------------------------------------------------

summary = pd.DataFrame(all_results)
summary = summary.sort_values(
    by="F1 Mean",
    ascending=False
)

fold_df = pd.DataFrame(fold_results)

summary.to_csv(
    RESULTS / "nested_cv_comparison.csv",
    index=False
)

fold_df.to_csv(
    RESULTS / "nested_cv_fold_results.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL NESTED CROSS-VALIDATION COMPARISON")
print("=" * 70)

print(summary.round(2).to_string(index=False))

print("\nBest performing model:",
      summary.iloc[0]["Model"])

print("\nFiles saved:")
print("1. results/nested_cv_comparison.csv")
print("2. results/nested_cv_fold_results.csv")

print("\nNested evaluation completed successfully.")
