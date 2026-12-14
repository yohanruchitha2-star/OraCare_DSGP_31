
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE / "uop_patient_mapping_v3.csv"
)

df = df[
    df["mapping_status"] == "provisional_match"
].copy()


def load_image(path):
    with Image.open(BASE / path) as img:
        img = img.convert("RGB")
        img = img.resize(
            (224, 224),
            Image.Resampling.LANCZOS
        )
        return np.asarray(img, dtype=np.float32)


errors = []

print("Validating candidate mappings...")

for i, (_, row) in enumerate(df.iterrows(), 1):

    try:
        prepared = load_image(row["prepared_path"])
        original = load_image(row["original_path"])

        rmse = np.sqrt(
            np.mean((prepared - original) ** 2)
        )

        errors.append(float(rmse))

    except OSError:
        errors.append(np.nan)

    if i % 500 == 0:
        print(f"Validated {i}/{len(df)}")

df["pixel_rmse"] = errors

print("\n=== VALIDATION RESULTS ===")

print("Total mappings:", len(df))
print("Unreadable pairs:", df["pixel_rmse"].isna().sum())

print("\nPixel RMSE statistics:")
print(df["pixel_rmse"].describe())

print("\nMatching error distribution:")

for threshold in [2, 5, 10, 15, 20]:
    count = (df["pixel_rmse"] <= threshold).sum()
    print(f"RMSE <= {threshold}: {count}")

df.to_csv(
    BASE / "uop_validated_mapping_v3.csv",
    index=False
)

print("\nValidation completed.")
