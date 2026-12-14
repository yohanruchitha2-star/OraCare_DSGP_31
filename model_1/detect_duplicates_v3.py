
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import cv2

BASE = Path(__file__).resolve().parent
DATASET = BASE / "suitable"

extensions = {".jpg", ".jpeg", ".png"}

paths = sorted([
    p for p in DATASET.rglob("*")
    if p.is_file()
    and p.suffix.lower() in extensions
])


def extract_features(path):
    with Image.open(path) as img:
        img = img.convert("RGB")
        img = img.resize((32, 32))
        rgb = np.asarray(img, dtype=np.float32)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    dct = cv2.dct(gray)
    low = dct[:8, :8].flatten()

    median = np.median(low[1:])

    return (low[1:] > median).astype(np.uint8)


features = []
flipped_features = []
valid_paths = []
unreadable = 0

print("Total images:", len(paths))
print("\nGenerating perceptual fingerprints...")

for i, path in enumerate(paths, 1):

    try:
        features.append(extract_features(path))

        with Image.open(path) as img:
            img = img.convert("RGB")
            img = img.resize((32, 32))
            rgb = np.asarray(img, dtype=np.float32)

        gray = cv2.cvtColor(
            rgb[:, ::-1].copy(),
            cv2.COLOR_RGB2GRAY
        )

        low = cv2.dct(gray)[:8, :8].flatten()

        flipped_features.append(
            (low[1:] > np.median(low[1:]))
            .astype(np.uint8)
        )

        valid_paths.append(path)

    except OSError:
        unreadable += 1

    if i % 1000 == 0:
        print(f"Processed {i}/{len(paths)}")

features = np.asarray(features)
flipped_features = np.asarray(flipped_features)

print("\nSearching for duplicate candidates...")

matcher = NearestNeighbors(
    metric="hamming",
    algorithm="brute",
    n_jobs=-1
)

matcher.fit(features)

pairs = {}


def search(query, reflected=False):

    for start in range(0, len(query), 256):

        distances, indices = matcher.radius_neighbors(
            query[start:start + 256],
            radius=6 / 63 + 1e-9
        )

        for offset, (ds, ids) in enumerate(
            zip(distances, indices)
        ):

            i = start + offset

            for distance, j in zip(ds, ids):

                j = int(j)

                if i == j:
                    continue

                key = tuple(sorted((i, j)))
                bits = round(float(distance) * 63)

                if key not in pairs or bits < pairs[key][0]:
                    pairs[key] = (bits, reflected)


search(features)
search(flipped_features, reflected=True)

rows = []
counts = Counter()

for (i, j), (distance, reflected) in pairs.items():

    a = valid_paths[i].relative_to(DATASET)
    b = valid_paths[j].relative_to(DATASET)

    same_dataset = a.parts[0] == b.parts[0]
    same_label = a.parts[1] == b.parts[1]

    counts["same_dataset" if same_dataset
           else "cross_dataset"] += 1

    if not same_label:
        counts["different_label"] += 1

    rows.append({
        "image_a": str(a),
        "image_b": str(b),
        "hash_distance": distance,
        "reflected": reflected,
        "same_dataset": same_dataset,
        "same_label": same_label
    })

columns = [
    "image_a", "image_b", "hash_distance",
    "reflected", "same_dataset", "same_label"
]

results = pd.DataFrame(rows, columns=columns)

results.to_csv(
    BASE / "duplicate_candidates_v3.csv",
    index=False
)

print("\n=== DUPLICATE SCREENING RESULTS ===")

print("Images checked:", len(valid_paths))
print("Unreadable images:", unreadable)
print("Candidate pairs:", len(results))
print("Same-dataset pairs:", counts["same_dataset"])
print("Cross-dataset pairs:", counts["cross_dataset"])
print("Different-label pairs:", counts["different_label"])

print("\nHash distance distribution:")
print(results["hash_distance"].value_counts().sort_index())

print("\nSaved: duplicate_candidates_v3.csv")
print("Screening completed.")
