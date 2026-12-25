
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parent

df = pd.read_csv(BASE / "Training.csv")

df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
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

print("=" * 65)
print("REPEATED CROSS-VALIDATION EVALUATION")
print("=" * 65)

print("Unique patterns:", len(X))
print("Features:", X.shape[1])
print("Disease classes:", y.nunique())
print("Minimum class samples:", y.value_counts().min())

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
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

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision_macro",
    "recall": "recall_macro",
    "f1": "f1_macro"
}

results = []

for name, model in models.items():

    print("\nEvaluating:", name)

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
        "Accuracy Mean": scores["test_accuracy"].mean() * 100,
        "Accuracy Std": scores["test_accuracy"].std() * 100,
        "Precision Mean": scores["test_precision"].mean() * 100,
        "Recall Mean": scores["test_recall"].mean() * 100,
        "F1 Mean": scores["test_f1"].mean() * 100,
        "F1 Std": scores["test_f1"].std() * 100
    })

    print("Mean Accuracy:",
          round(scores["test_accuracy"].mean() * 100, 2), "%")

    print("Mean Macro F1:",
          round(scores["test_f1"].mean() * 100, 2), "%")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Mean",
    ascending=False
)

print("\n" + "=" * 65)
print("FINAL REPEATED CV COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

results_df.to_csv(
    BASE / "results" / "repeated_cv_comparison.csv",
    index=False
)

print("\nResults saved successfully.")
