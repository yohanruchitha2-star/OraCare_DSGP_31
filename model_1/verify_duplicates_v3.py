
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATASET = BASE / "suitable"

df = pd.read_csv(
    BASE / "duplicate_candidates_v3.csv"
)


def load_image(path):
    with Image.open(DATASET / path) as img:
        img = img.convert("RGB")
        img = img.resize(
            (224, 224),
            Image.Resampling.LANCZOS
        )

        return np.asarray(img, dtype=np.float32)


def rmse(a, b):
    return float(
        np.sqrt(np.mean((a - b) ** 2))
    )


errors = []
orientations = []

print("Verifying duplicate candidates...")

for _, row in df.iterrows():

    a = load_image(row["image_a"])
    b = load_image(row["image_b"])

    normal_error = rmse(a, b)
    flipped_error = rmse(a, b[:, ::-1])

    errors.append(
        min(normal_error, flipped_error)
    )

    orientations.append(
        "normal"
        if normal_error <= flipped_error
        else "flipped"
    )

df["pixel_rmse"] = errors
df["best_orientation"] = orientations

df["verification_status"] = "requires_review"

df.loc[
    df["pixel_rmse"] <= 5,
    "verification_status"
] = "strong_duplicate"

print("\n=== VERIFICATION RESULTS ===")

print("Total candidate pairs:", len(df))

print("\nVerification status:")
print(df["verification_status"].value_counts())

print("\nPixel RMSE statistics:")
print(df["pixel_rmse"].describe())

print("\nSimilarity distribution:")

for threshold in [2, 5, 10, 15, 20]:
    print(
        f"RMSE <= {threshold}:",
        (df["pixel_rmse"] <= threshold).sum()
    )

strong = df[
    df["verification_status"] == "strong_duplicate"
]

print(
    "\nStrong duplicate pairs:",
    len(strong)
)

print(
    "Strong duplicates with conflicting labels:",
    (strong["same_label"] == False).sum()
)

print("\nStrong duplicates by dataset:")

print(
    strong["image_a"]
    .apply(lambda x: Path(x).parts[0])
    .value_counts()
)

df.to_csv(
    BASE / "verified_duplicates_v3.csv",
    index=False
)

print("\nSaved: verified_duplicates_v3.csv")
print("Verification completed.")
