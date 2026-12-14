
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "manifest.csv"
DATA = ROOT / "suitable"

df = pd.read_csv(MANIFEST)

print("=== TRAINING DATA PREPARATION ===")

# Select records marked suitable
df["Split"] = df["Split"].astype(str).str.strip().str.lower()
suitable = df[df["Split"] == "suitable"].copy()

print("Suitable manifest rows:", len(suitable))

print("\nLabels:")
print(suitable["Label"].value_counts(dropna=False))

print("\nSource datasets:")
print(suitable["Dataset"].value_counts(dropna=False))

print("\nExample organised paths:")
print(suitable["OrganizedPath"].head(5).to_string(index=False))

print("\nPatient ID column available:",
      any("patient" in col.lower()
          for col in suitable.columns))

print("\nDuplicate image IDs:",
      suitable["ImageID"].duplicated().sum())

print("\nPreparation inspection complete.")
