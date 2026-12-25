
import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
TEST_DATA_PATH = BASE_DIR / "Testing.csv"

OUTPUT_DIR = BASE_DIR / "holdout_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# HEADER
# ============================================================

print("=" * 65)
print("INDEPENDENT HOLDOUT EVALUATION - RANDOM FOREST")
print("=" * 65)

# ============================================================
# 1. LOAD MODEL METADATA
# ============================================================

if not METADATA_PATH.exists():
    raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

features = metadata["features"]
classes = metadata["classes"]

print("\n[1] MODEL METADATA")
print("Model:", metadata.get("model_name", "Unknown"))
print("Training patterns:", metadata.get("training_patterns", "Not available"))
print("Expected features:", len(features))
print("Disease classes:", len(classes))

# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

print("\n[2] MODEL LOADED")
print("Model type:", type(model).__name__)
print("Model classes:", len(model.classes_))
print("Model input features:", model.n_features_in_)

if model.n_features_in_ != len(features):
    raise ValueError(
        f"Feature mismatch: model expects {model.n_features_in_}, "
        f"but metadata contains {len(features)} features."
    )

# ============================================================
# 3. LOAD TEST DATASET
# ============================================================

if not TEST_DATA_PATH.exists():
    raise FileNotFoundError(f"Testing dataset not found: {TEST_DATA_PATH}")

df = pd.read_csv(TEST_DATA_PATH)

print("\n[3] TEST DATASET")
print("Dataset shape:", df.shape)

if "prognosis" not in df.columns:
    raise ValueError("Target column 'prognosis' is missing.")

if df.columns.duplicated().any():
    duplicates = df.columns[df.columns.duplicated()].tolist()
    raise ValueError(f"Duplicate column names found: {duplicates}")

# ============================================================
# 4. VALIDATE AND SELECT FEATURES
# ============================================================

missing_features = [f for f in features if f not in df.columns]
extra_features = [
    c for c in df.columns
    if c not in features and c != "prognosis"
]

if missing_features:
    raise ValueError(
        f"Testing dataset is missing required features: {missing_features}"
    )

print("\n[4] FEATURE VALIDATION")
print("Required features:", len(features))
print("Missing features:", len(missing_features))
print("Extra features ignored:", extra_features)

# Select exactly the features used during model training.
# This also preserves their original order.
X_test = df.loc[:, features].copy()
y_test = df["prognosis"].astype(str).str.strip()

# Validate feature values
if X_test.isnull().any().any():
    raise ValueError("Missing values found in test features.")

if not all(pd.api.types.is_numeric_dtype(X_test[col]) for col in X_test.columns):
    raise ValueError("Non-numeric values found in test features.")

if not np.isfinite(X_test.to_numpy(dtype=float)).all():
    raise ValueError("Infinite or invalid numeric values found in test features.")

if y_test.isnull().any() or (y_test == "").any():
    raise ValueError("Missing or empty target labels found.")

# Validate target classes
unknown_classes = sorted(set(y_test) - set(classes))

if unknown_classes:
    raise ValueError(
        f"Test dataset contains classes not present in metadata: {unknown_classes}"
    )

print("Test samples:", len(X_test))
print("Test disease classes:", y_test.nunique())

# ============================================================
# 5. VERIFY MODEL FEATURE ORDER
# ============================================================

if hasattr(model, "feature_names_in_"):
    model_features = list(model.feature_names_in_)

    if model_features != features:
        raise ValueError(
            "Feature order in metadata does not match the trained model."
        )

print("\n[5] FEATURE ORDER VERIFIED")

# ============================================================
# 6. GENERATE PREDICTIONS
# ============================================================

print("\n[6] GENERATING PREDICTIONS...")

y_pred = model.predict(X_test)
y_pred = pd.Series(y_pred).astype(str)

if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(X_test)
    confidence = np.max(probabilities, axis=1)
else:
    confidence = np.full(len(y_pred), np.nan)

# ============================================================
# 7. CALCULATE EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

macro_precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)

macro_recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)

macro_f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

weighted_precision = precision_score(
    y_test, y_pred, average="weighted", zero_division=0
)

weighted_recall = recall_score(
    y_test, y_pred, average="weighted", zero_division=0
)

weighted_f1 = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

# ============================================================
# 8. PRINT RESULTS
# ============================================================

print("\n" + "=" * 65)
print("HOLDOUT EVALUATION RESULTS")
print("=" * 65)

print(f"Test samples          : {len(y_test)}")
print(f"Accuracy              : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Macro Precision       : {macro_precision:.4f}")
print(f"Macro Recall          : {macro_recall:.4f}")
print(f"Macro F1-score        : {macro_f1:.4f}")
print(f"Weighted Precision    : {weighted_precision:.4f}")
print(f"Weighted Recall       : {weighted_recall:.4f}")
print(f"Weighted F1-score     : {weighted_f1:.4f}")

print("\n" + "=" * 65)
print("CLASSIFICATION REPORT")
print("=" * 65)

report_dict = classification_report(
    y_test,
    y_pred,
    labels=classes,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()
print(report_df.to_string())

# ============================================================
# 9. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=classes
)

cm_df = pd.DataFrame(
    cm,
    index=classes,
    columns=classes
)

# ============================================================
# 10. SAVE PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({
    "Actual_Disease": y_test,
    "Predicted_Disease": y_pred,
    "Correct": y_test.to_numpy() == y_pred.to_numpy(),
    "Prediction_Confidence": confidence
})

predictions_path = OUTPUT_DIR / "holdout_predictions.csv"
predictions_df.to_csv(predictions_path, index=False)

# ============================================================
# 11. SAVE CLASSIFICATION REPORT
# ============================================================

report_path = OUTPUT_DIR / "classification_report.csv"
report_df.to_csv(report_path)

# ============================================================
# 12. SAVE CONFUSION MATRIX
# ============================================================

confusion_path = OUTPUT_DIR / "confusion_matrix.csv"
cm_df.to_csv(confusion_path)

# ============================================================
# 13. SAVE SUMMARY JSON
# ============================================================

summary = {
    "evaluation_type": "Holdout evaluation",
    "model_name": metadata.get("model_name", "Random Forest"),
    "test_samples": int(len(y_test)),
    "number_of_features": int(len(features)),
    "number_of_classes": int(len(classes)),
    "accuracy": float(accuracy),
    "accuracy_percentage": float(accuracy * 100),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1_score": float(macro_f1),
    "weighted_precision": float(weighted_precision),
    "weighted_recall": float(weighted_recall),
    "weighted_f1_score": float(weighted_f1),
    "correct_predictions": int((y_test.to_numpy() == y_pred.to_numpy()).sum()),
    "incorrect_predictions": int((y_test.to_numpy() != y_pred.to_numpy()).sum())
}

summary_path = OUTPUT_DIR / "holdout_summary.json"

with open(summary_path, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

# ============================================================
# 14. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("EVALUATION COMPLETED")
print("=" * 65)

print("\nSaved result files:")
print("1.", predictions_path)
print("2.", report_path)
print("3.", confusion_path)
print("4.", summary_path)

print("\nCorrect predictions:",
      int((y_test.to_numpy() == y_pred.to_numpy()).sum()))

print("Incorrect predictions:",
      int((y_test.to_numpy() != y_pred.to_numpy()).sum()))

print("\nAll evaluation files saved successfully.")
print("=" * 65)
