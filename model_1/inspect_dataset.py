
from pathlib import Path
import pandas as pd

# Change this to your actual UOP dataset folder
DATASET = Path(__file__).resolve().parent
# Find image and metadata files
images = list(DATASET.rglob("*.jpg"))
csv_files = list(DATASET.rglob("*.csv"))
json_files = list(DATASET.rglob("*.json"))

print("Total JPG images:", len(images))

print("\nCSV files:")
for file in csv_files:
    print("-", file.name)

print("\nJSON files:")
for file in json_files:
    print("-", file.name)

# Inspect image-level metadata
for file in csv_files:
    if "imagewise" in file.name.lower():
        df = pd.read_csv(file)

        print("\nImagewise CSV columns:")
        print(df.columns.tolist())

        print("\nTotal metadata rows:", len(df))

        if "Category" in df.columns:
            print("\nClass distribution:")
            print(df["Category"].value_counts())

        image_names = {
            p.stem.lower() for p in images
        }

        if "Image Name" in df.columns:
            matched = df["Image Name"].astype(str).apply(
                lambda x: Path(x).stem.lower() in image_names
            )
            print("\nImages matching CSV:", matched.sum())
            print("Unmatched CSV rows:", (~matched).sum())


# Patient-level dataset inspection

patient_file = DATASET / "Patientwise_Data.csv"
patient_df = pd.read_csv(patient_file)

print("\n--- PATIENT DATA ---")
print("Total patient records:", len(patient_df))
print("Columns:", patient_df.columns.tolist())

print(
    "Unique patient IDs:",
    patient_df["Patient ID"].nunique()
)

print(
    "Duplicate patient IDs:",
    patient_df["Patient ID"].duplicated().sum()
)

# Extract patient ID from image name
image_df = pd.read_csv(
    DATASET / "Imagewise_Data.csv"
)

image_df["Patient ID"] = (
    image_df["Image Name"]
    .astype(str)
    .str.rsplit("-", n=1)
    .str[0]
)

print("\n--- IMAGE-PATIENT MATCHING ---")
print(
    "Unique patients in image metadata:",
    image_df["Patient ID"].nunique()
)

unmatched = ~image_df["Patient ID"].isin(
    patient_df["Patient ID"]
)

print(
    "Images without matching patient records:",
    unmatched.sum()
)

print("\n--- PATIENT CATEGORY COUNTS ---")
print(
    image_df.groupby("Category")["Patient ID"]
    .nunique()
)
