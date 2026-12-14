
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

manifest = pd.read_csv(
    BASE_DIR / "manifest.csv",
    dtype=str
)

images = pd.read_csv(
    BASE_DIR / "Imagewise_Data.csv",
    dtype=str
)

print("\n=== UOP MANIFEST ===")

uop = manifest[
    manifest["Dataset"].str.strip().str.upper() == "UOP"
].copy()

print("Total UOP records:", len(uop))

print("\nSplit distribution:")
print(uop["Split"].value_counts(dropna=False))

print("\nMissing ImageIDs:")
print(uop["ImageID"].isna().sum())

print("\nDuplicate ImageIDs:")
print(uop["ImageID"].duplicated().sum())


def normalize_name(value):
    if pd.isna(value):
        return ""

    return Path(
        str(value).strip().replace("\\", "/")
    ).stem.upper()


original_names = set(
    images["Image Name"].map(normalize_name)
)

uop["metadata_match"] = (
    uop["ImageID"]
    .map(normalize_name)
    .isin(original_names)
)

print("\n=== DIRECT METADATA MATCHING ===")

print("Matched:", uop["metadata_match"].sum())
print("Unmatched:", (~uop["metadata_match"]).sum())

print("\nMatches by split:")

print(
    uop.groupby("Split")["metadata_match"]
    .agg(["count", "sum"])
)

print("\n=== ORGANIZED PATH CHECK ===")

print(
    "Missing organized paths:",
    uop["OrganizedPath"].isna().sum()
)

print("\n=== ALL DATASET SPLITS ===")

print(
    pd.crosstab(
        manifest["Dataset"],
        manifest["Split"]
    )
)

print("\nInspection completed.")
