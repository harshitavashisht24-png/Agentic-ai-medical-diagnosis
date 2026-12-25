import json
from pathlib import Path

import joblib
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "evaluation" / "disease_prediction" / "models"

MODEL_PATH = MODEL_DIR / "best_model.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


# --------------------------------------------------
# LOAD MODEL AND METADATA
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not METADATA_PATH.exists():
    raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

FEATURES = metadata["features"]
CLASSES = metadata["classes"]


# --------------------------------------------------
# VALIDATE MODEL
# --------------------------------------------------

if model.n_features_in_ != len(FEATURES):
    raise ValueError("Model feature count does not match metadata.")

if list(model.feature_names_in_) != FEATURES:
    raise ValueError("Model feature order does not match metadata.")


# --------------------------------------------------
# DISEASE PREDICTION
# --------------------------------------------------

def predict_disease(confirmed_features):

    """
    Predicts experimental disease-class possibilities
    from explicitly confirmed dataset symptoms.

    This is not a medical diagnosis.
    """

    if not confirmed_features:
        return {
            "success": False,
            "message": "Please select at least one confirmed symptom."
        }

    # Validate selected features
    invalid_features = [
        symptom for symptom in confirmed_features
        if symptom not in FEATURES
    ]

    if invalid_features:
        return {
            "success": False,
            "message": "Some selected symptoms are not valid model features.",
            "invalid_features": invalid_features
        }

    # Create a zero-filled feature vector
    input_data = {feature: 0 for feature in FEATURES}

    # Mark explicitly confirmed symptoms as present
    for symptom in confirmed_features:
        input_data[symptom] = 1

    # Preserve the exact training feature order
    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    # Generate predictions
    probabilities = model.predict_proba(input_df)[0]

    # Get top three model outputs
    ranked_indices = probabilities.argsort()[::-1][:3]

    predictions = []

    for index in ranked_indices:
        predictions.append({
            "class": str(model.classes_[index]),
            "score": round(float(probabilities[index]) * 100, 2)
        })

    return {
        "success": True,
        "model": metadata["model_name"],
        "predictions": predictions,
        "selected_symptoms": confirmed_features,
        "notice": (
            "Experimental dataset-based predictions only. "
            "Scores are model outputs, not clinical probabilities "
            "or a medical diagnosis."
        )
    }


# --------------------------------------------------
# BASIC TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("DISEASE PREDICTION AGENT TEST")
    print("=" * 60)

    print(f"\nModel: {metadata['model_name']}")
    print(f"Features: {len(FEATURES)}")
    print(f"Disease classes: {len(CLASSES)}")

    # Test using one exact feature from metadata
    test_symptoms = [FEATURES[0]]

    result = predict_disease(test_symptoms)

    print("\nTest result:")
    print(json.dumps(result, indent=4))

    print("\nTEST COMPLETED")