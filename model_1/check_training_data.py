
from pathlib import Path
import pandas as pd
from collections import Counter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "suitable"
MANIFEST = ROOT / "manifest.csv"

print("=== DATASET CHECK ===")

if not DATA.is_dir():
    raise FileNotFoundError("suitable folder not found")

if not MANIFEST.is_file():
    raise FileNotFoundError("manifest.csv not found")

df = pd.read_csv(MANIFEST)

print("\nManifest columns:")
print(df.columns.tolist())

print("\nTotal manifest rows:", len(df))

print("\nFolders inside suitable:")
for folder in sorted(DATA.iterdir()):
    if folder.is_dir():
        print("-", folder.name)

image_extensions = {".jpg", ".jpeg", ".png", ".webp"}

images = [
    p for p in DATA.rglob("*")
    if p.is_file() and p.suffix.lower() in image_extensions
]

print("\nTotal image files:", len(images))

print("\nImage counts by parent folder:")
counts = Counter(p.parent.name for p in images)

for folder, count in sorted(counts.items()):
    print(f"{folder}: {count}")

print("\nExample relative image paths:")
for path in images[:8]:
    print(path.relative_to(DATA))

print("\nDataset check complete!")
