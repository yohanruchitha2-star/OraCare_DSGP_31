
from pathlib import Path
from PIL import Image
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

BASE_DIR = Path(__file__).resolve().parent

ORIGINAL_DIR = BASE_DIR / "Images"
PREPARED_DIR = BASE_DIR / "suitable" / "uop"

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_images(folder):
    return sorted([
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    ])


def extract_features(path):
    with Image.open(path) as img:
        img = img.convert("RGB")
        img = img.resize(
            (32, 32),
            Image.Resampling.LANCZOS
        )

        return (
            np.asarray(img, dtype=np.float32)
            .flatten() / 255.0
        )


originals = get_images(ORIGINAL_DIR)
prepared = get_images(PREPARED_DIR)

original_features = []
valid_originals = []
prepared_features = []
valid_prepared = []

errors = Counter()

print("Original images:", len(originals))
print("Prepared images:", len(prepared))

print("\nExtracting original image features...")

for i, path in enumerate(originals, 1):
    try:
        original_features.append(extract_features(path))
        valid_originals.append(path)
    except OSError:
        errors["original"] += 1

    if i % 500 == 0:
        print(f"Processed {i}/{len(originals)}")

print("\nExtracting prepared image features...")

for i, path in enumerate(prepared, 1):
    try:
        prepared_features.append(extract_features(path))
        valid_prepared.append(path)
    except OSError:
        errors["prepared"] += 1

    if i % 500 == 0:
        print(f"Processed {i}/{len(prepared)}")

original_features = np.array(original_features)
prepared_features = np.array(prepared_features)

print("\nSearching for visually similar images...")

matcher = NearestNeighbors(
    n_neighbors=2,
    metric="euclidean",
    algorithm="brute",
    n_jobs=-1
)

matcher.fit(original_features)

distances, indices = matcher.kneighbors(
    prepared_features
)

rows = []

for i, path in enumerate(valid_prepared):

    best_distance = float(distances[i][0])
    second_distance = float(distances[i][1])

    ratio = best_distance / max(
        second_distance, 1e-8
    )

    rows.append({
        "prepared_path": str(
            path.relative_to(BASE_DIR)
        ),
        "original_path": str(
            valid_originals[indices[i][0]]
            .relative_to(BASE_DIR)
        ),
        "second_candidate": str(
            valid_originals[indices[i][1]]
            .relative_to(BASE_DIR)
        ),
        "best_distance": best_distance,
        "second_distance": second_distance,
        "distance_ratio": ratio
    })

results = pd.DataFrame(rows)

output = BASE_DIR / "uop_visual_candidates_v3.csv"

results.to_csv(output, index=False)

print("\n=== MATCHING SUMMARY ===")

print("Candidate mappings:", len(results))
print("Unreadable originals:", errors["original"])
print("Unreadable prepared:", errors["prepared"])

print("\nBest distance statistics:")
print(results["best_distance"].describe())

print("\nDistance ratio statistics:")
print(results["distance_ratio"].describe())

print("\nCandidate distance distribution:")

for threshold in [0.5, 1, 2, 3, 5]:
    count = (
        results["best_distance"] <= threshold
    ).sum()

    print(f"Distance <= {threshold}: {count}")

print("\nSaved:", output.name)
print("Matching completed.")
