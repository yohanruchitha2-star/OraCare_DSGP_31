
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "suitable"

SEED = 42

EXTENSIONS = {".jpg", ".jpeg", ".png"}
CLASSES = {"cancer", "not_cancer", "opmd"}

# Collect all prepared images
rows = []

for path in sorted(DATA.rglob("*")):

    if not path.is_file():
        continue

    if path.suffix.lower() not in EXTENSIONS:
        continue

    relative = path.relative_to(DATA)

    source = relative.parts[0]
    label = relative.parts[1]

    if label not in CLASSES:
        continue

    rows.append({
        "image_path": path.relative_to(ROOT).as_posix(),
        "dataset": source,
        "label": label
    })

df = pd.DataFrame(rows)

print("Original image count:", len(df))

assert len(df) == 6567
assert df["image_path"].is_unique

# Load validated UOP mappings
mapping = pd.read_csv(
    ROOT / "uop_validated_mapping_v3.csv"
)

mapping = mapping[
    (mapping["pixel_rmse"] <= 5)
    & mapping["patient_group"].notna()
].copy()

mapping["prepared_path"] = (
    mapping["prepared_path"]
    .str.replace("\\", "/", regex=False)
)

assert mapping["prepared_path"].is_unique

patient_lookup = dict(zip(
    mapping["prepared_path"],
    mapping["patient_group"]
))

df["patient_group"] = (
    df["image_path"].map(patient_lookup)
)

# Exclude unresolved UOP images
unresolved = (
    (df["dataset"] == "uop")
    & df["patient_group"].isna()
)

print("Excluded unresolved UOP images:", unresolved.sum())

assert unresolved.sum() == 12

df = df[~unresolved].copy()
df = df.reset_index(drop=True)

# Union-find grouping
parent = {
    path: path
    for path in df["image_path"]
}


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]

    return x


def union(a, b):
    parent[find(b)] = find(a)


# Group images belonging to the same UOP patient
for _, group in df.dropna(
    subset=["patient_group"]
).groupby("patient_group"):

    paths = group["image_path"].tolist()

    for path in paths[1:]:
        union(paths[0], path)

# Group all detected duplicate candidates
duplicates = pd.read_csv(
    ROOT / "verified_duplicates_v3.csv"
)

grouped_pairs = 0

for _, row in duplicates.iterrows():

    a = "suitable/" + row["image_a"].replace("\\", "/")
    b = "suitable/" + row["image_b"].replace("\\", "/")

    if a in parent and b in parent:
        union(a, b)
        grouped_pairs += 1

df["group_id"] = df["image_path"].map(find)

print("Grouped duplicate candidates:", grouped_pairs)

print("Remaining images:", len(df))
print("Total independent grouping units:",
      df["group_id"].nunique())

# Stratify using disease class and dataset source
df["stratum"] = (
    df["dataset"] + "_" + df["label"]
)

# Approximately 70% train, 15% validation, 15% test
splitter = StratifiedGroupKFold(
    n_splits=7,
    shuffle=True,
    random_state=SEED
)

df["fold"] = -1

for fold, (_, indices) in enumerate(
    splitter.split(
        df,
        y=df["stratum"],
        groups=df["group_id"]
    )
):
    df.loc[indices, "fold"] = fold

assert (df["fold"] >= 0).all()

df["split"] = "train"

df.loc[df["fold"] == 0, "split"] = "test"
df.loc[df["fold"] == 1, "split"] = "validation"

# Verify group independence
group_overlap = (
    df.groupby("group_id")["split"]
    .nunique() > 1
).sum()

patient_overlap = (
    df.dropna(subset=["patient_group"])
    .groupby("patient_group")["split"]
    .nunique() > 1
).sum()

assert group_overlap == 0
assert patient_overlap == 0

print("\n=== V3 DATASET SPLIT ===")

print("\nTotal images:", len(df))

print("\nSplit counts:")
print(df["split"].value_counts())

print("\nSplit percentages:")
print(
    (df["split"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nDisease class distribution:")
print(pd.crosstab(df["label"], df["split"]))

print("\nDataset source distribution:")
print(pd.crosstab(df["dataset"], df["split"]))

print("\nSource and class distribution:")
print(pd.crosstab(df["stratum"], df["split"]))

print("\nUOP patient groups per split:")
print(
    df[df["dataset"] == "uop"]
    .groupby("split")["patient_group"]
    .nunique()
)

print("\n=== LEAKAGE CHECK ===")

print("Group overlap:", group_overlap)
print("Known patient overlap:", patient_overlap)

# Save private reproducible split
output = ROOT / "dataset_split_v3.csv"

df.to_csv(output, index=False)

print("\nSaved:", output.name)
print("Dataset splitting completed.")
