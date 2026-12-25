
from pathlib import Path

# Evaluation dataset location
BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "test_cases.json"

# Diseases supported by the current medical knowledge base
DISEASES = [
    "common_cold",
    "dengue",
    "influenza",
    "malaria",
    "typhoid",
    "pneumonia",
    "asthma",
    "migraine",
]

# Medical specialties associated with each disease
SPECIALTY = {
    "common_cold": "General Medicine",
    "dengue": "Infectious Disease",
    "influenza": "General Medicine",
    "malaria": "Infectious Disease",
    "typhoid": "Infectious Disease",
    "pneumonia": "Pulmonology",
    "asthma": "Pulmonology",
    "migraine": "Neurology",
}
