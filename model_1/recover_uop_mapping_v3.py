
from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image
import hashlib

BASE_DIR = Path(__file__).resolve().parent

ORIGINAL_DIR = BASE_DIR / "Images"
PREPARED_DIR = BASE_DIR / "suitable" / "uop"

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_images(folder):
    return [
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    ]


def fingerprint(path):
    with Image.open(path) as img:
        img = img.convert("RGB")
        img = img.resize(
            (224, 224),
            Image.Resampling.BILINEAR
        )

        return hashlib.sha256(
            img.tobytes()
        ).hexdigest()


originals = get_images(ORIGINAL_DIR)
prepared = get_images(PREPARED_DIR)

print("Original images:", len(originals))
print("Prepared images:", len(prepared))

print("\nIndexing original images...")

original_index = defaultdict(list)
counts_original_errors = 0

for i, path in enumerate(originals, 1):

    try:
        original_index[fingerprint(path)].append(path)
    except OSError:
        counts_original_errors += 1
        continue

    if i % 500 == 0:
        print(f"Indexed {i}/{len(originals)}")

print("\nMatching prepared images...")

counts = Counter()

for i, path in enumerate(prepared, 1):

    matches = original_index.get(
        fingerprint(path), []
    )

    if len(matches) == 1:
        counts["unique_match"] += 1

    elif len(matches) > 1:
        counts["ambiguous_match"] += 1

    else:
        counts["unmatched"] += 1

    if i % 500 == 0:
        print(f"Checked {i}/{len(prepared)}")

print("\n=== MATCHING RESULTS ===")

for status in [
    "unique_match",
    "ambiguous_match",
    "unmatched"
]:
    print(f"{status}: {counts[status]}")

print(
    "Matching rate:",
    round(
        counts["unique_match"]
        / len(prepared) * 100, 2
    ),
    "%"
)

print("\nInspection completed.")
