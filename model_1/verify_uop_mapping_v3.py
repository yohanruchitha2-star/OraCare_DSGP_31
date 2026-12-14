
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

matches = pd.read_csv(
    BASE_DIR / "uop_visual_candidates_v3.csv"
)

patients = pd.read_csv(
    BASE_DIR / "Patientwise_Data.csv",
    dtype=str
)

patient_ids = set(
    patients["Patient ID"]
    .dropna()
    .str.strip()
    .str.upper()
)


def find_patient(path):
    name = Path(path).stem.upper()

    candidates = [
        pid for pid in patient_ids
        if name == pid
        or name.startswith(pid + "-")
    ]

    if len(candidates) == 1:
        return candidates[0]

    return None


matches["patient_id"] = (
    matches["original_path"].apply(find_patient)
)

matches["second_patient_id"] = (
    matches["second_candidate"].apply(find_patient)
)

matches["same_patient"] = (
    matches["patient_id"].notna()
    & matches["second_patient_id"].notna()
    & (
        matches["patient_id"]
        == matches["second_patient_id"]
    )
)

print("\n=== PATIENT MAPPING SUMMARY ===")

print("Total prepared images:", len(matches))

print(
    "Candidate patient IDs recovered:",
    matches["patient_id"].notna().sum()
)

print(
    "Missing patient IDs:",
    matches["patient_id"].isna().sum()
)

print(
    "Unique candidate patients:",
    matches["patient_id"].nunique()
)

print("\n=== MATCH CONFIDENCE ===")

for threshold in [0.05, 0.1, 0.2, 0.5, 0.9]:

    print(
        f"Distance ratio <= {threshold}:",
        (matches["distance_ratio"] <= threshold).sum()
    )

ambiguous = matches[
    matches["distance_ratio"] > 0.1
]

print("\nAmbiguous candidates:", len(ambiguous))

print(
    "Ambiguous candidates with same patient:",
    ambiguous["same_patient"].sum()
)

print(
    "Ambiguous candidates requiring review:",
    (~ambiguous["same_patient"]).sum()
)

print(
    "Repeated original mappings:",
    matches["original_path"].duplicated().sum()
)

print("\nVerification inspection completed.")


# Save provisional patient mappings

matches["mapping_status"] = "requires_review"

strong = (
    (matches["distance_ratio"] <= 0.05)
    & matches["patient_id"].notna()
)

same_patient = matches["same_patient"]

matches.loc[
    strong | same_patient,
    "mapping_status"
] = "provisional_match"

matches["patient_group"] = (
    "UOP_" + matches["patient_id"]
)

matches.loc[
    matches["mapping_status"] == "requires_review",
    "patient_group"
] = pd.NA

output = BASE_DIR / "uop_patient_mapping_v3.csv"

matches.to_csv(output, index=False)

print("\n=== SAVED PATIENT MAPPING ===")

print(matches["mapping_status"].value_counts())

print(
    "Mapped patient groups:",
    matches["patient_group"].nunique()
)

print("Saved:", output.name)
