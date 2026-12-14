
from pathlib import Path
from collections import Counter
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

images = pd.read_csv(
    BASE_DIR / "Imagewise_Data.csv",
    dtype=str
)

patients = pd.read_csv(
    BASE_DIR / "Patientwise_Data.csv",
    dtype=str
)

manifest = pd.read_csv(
    BASE_DIR / "manifest.csv",
    dtype=str
)

patient_ids = set(
    patients["Patient ID"]
    .dropna()
    .str.strip()
    .str.upper()
)

image_names = (
    images["Image Name"]
    .fillna("")
    .str.strip()
    .apply(lambda x: Path(x).stem.upper())
)

print("\n=== PATIENT METADATA ===")

print("Image records:", len(images))
print("Patient records:", len(patients))
print("Unique patient IDs:", len(patient_ids))

print("\n=== ORIGINAL MATCHING METHOD ===")

old_matches = image_names.str.rsplit(
    "-", n=1
).str[0].isin(patient_ids)

print("Matched:", old_matches.sum())
print("Unmatched:", (~old_matches).sum())

print("\n=== IMPROVED MATCHING METHOD ===")

sorted_ids = sorted(
    patient_ids,
    key=len,
    reverse=True
)

match_counts = Counter()

for name in image_names:

    candidates = [
        pid for pid in sorted_ids
        if name == pid or name.startswith(pid + "-")
    ]

    if len(candidates) == 1:
        match_counts["unique_match"] += 1

    elif len(candidates) > 1:
        match_counts["ambiguous_match"] += 1

    else:
        match_counts["unmatched"] += 1

for status, count in match_counts.items():
    print(f"{status}: {count}")

print("\n=== MANIFEST STRUCTURE ===")

print("Columns:", manifest.columns.tolist())
print("Total records:", len(manifest))

print("\nDataset distribution:")
print(manifest["Dataset"].value_counts())

print("\n=== ORIGINAL IMAGE DIRECTORY ===")

original_dir = BASE_DIR / "Images"

extensions = {".jpg", ".jpeg", ".png"}

original_images = [
    p for p in original_dir.rglob("*")
    if p.is_file()
    and p.suffix.lower() in extensions
]

print("Original images:", len(original_images))

print("\n=== PREPARED DATASET ===")

prepared_dir = BASE_DIR / "suitable"

for folder in sorted(prepared_dir.iterdir()):

    if folder.is_dir():

        count = sum(
            1 for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in extensions
        )

        print(f"{folder.name}: {count}")

print("\nInspection completed.")
