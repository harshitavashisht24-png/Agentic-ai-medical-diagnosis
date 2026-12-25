
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent

train = pd.read_csv(BASE / "Training.csv")
test = pd.read_csv(BASE / "Testing.csv")

target = "prognosis"

# Remove empty/unnamed CSV columns
train = train.loc[:, ~train.columns.astype(str).str.startswith("Unnamed:")]
test = test.loc[:, ~test.columns.astype(str).str.startswith("Unnamed:")]

# Identify symptom features
features = [c for c in train.columns if c != target]

print("=" * 65)
print("DISEASE DATASET - LEAKAGE AUDIT")
print("=" * 65)

print("\n1. DATASET INFORMATION")
print("Training records:", len(train))
print("Testing records:", len(test))
print("Training symptom features:", len(features))
print("Testing columns:", len(test.columns))
print("Disease classes:", train[target].nunique())

# Check column differences
missing = sorted(set(features) - set(test.columns))
extra = sorted(set(test.columns) - set(features + [target]))

print("\n2. COLUMN ALIGNMENT")
print("Features missing from Testing:", missing)
print("Extra Testing columns:", extra)

# Align test features with training features
test_aligned = test.reindex(columns=features, fill_value=0)

def create_signatures(df):
    return df[features].fillna(0).astype(str).apply(
        lambda row: tuple(row), axis=1
    )

train_signatures = create_signatures(train)
test_signatures = create_signatures(test_aligned)

print("\n3. TRAINING DUPLICATES")
print("Unique training patterns:", train_signatures.nunique())
print("Duplicate records:",
      len(train) - train_signatures.nunique())

# Conflicting labels
pattern_labels = pd.DataFrame({
    "signature": train_signatures,
    "disease": train[target]
})

label_counts = pattern_labels.groupby("signature")["disease"].nunique()
conflicts = label_counts[label_counts > 1]

print("\n4. CONFLICTING LABELS")
print("Patterns associated with multiple diseases:", len(conflicts))

# Train-test overlap
train_set = set(train_signatures)
test_set = set(test_signatures)

overlap = train_set.intersection(test_set)

print("\n5. TRAIN-TEST OVERLAP")
print("Testing unique patterns:", len(test_set))
print("Patterns also found in training:", len(overlap))

if len(test_set):
    print("Overlap percentage:",
          round(len(overlap) / len(test_set) * 100, 2), "%")

# Unique patterns per disease
unique_data = train.drop_duplicates(subset=features)

distribution = unique_data[target].value_counts().sort_values()

print("\n6. UNIQUE PATTERNS PER DISEASE")
print(distribution.to_string())

distribution_df = pd.DataFrame({
    "Disease": distribution.index,
    "Unique_Patterns": distribution.values
})

distribution_df.to_csv(
    BASE / "dataset_audit_distribution.csv",
    index=False
)

print("\n7. AUDIT COMPLETED")
print("Saved: dataset_audit_distribution.csv")
print("=" * 65)
