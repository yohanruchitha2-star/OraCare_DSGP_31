from pathlib import Path
import json

import tensorflow as tf
from model import build_model, CLASS_NAMES

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "suitable"
OUTPUT_DIR = ROOT / "trained_models_baseline_v2"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

OUTPUT_DIR.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# Collect images from all four source datasets
extensions = {".jpg", ".jpeg", ".png"}

paths = []
labels = []

for source in DATA_DIR.iterdir():
    if not source.is_dir():
        continue

    for label_index, class_name in enumerate(CLASS_NAMES):
        class_folder = source / class_name

        if not class_folder.exists():
            continue

        for file in class_folder.rglob("*"):
            if file.is_file() and file.suffix.lower() in extensions:
                paths.append(str(file))
                labels.append(label_index)

if not paths:
    raise RuntimeError("No training images found!")

print("Total images:", len(paths))
print("Class order:", CLASS_NAMES)

import csv

split_file = ROOT / "trained_models_weighted_v2" / "dataset_splits.csv"

train_paths, train_labels = [], []
val_paths, val_labels = [], []
test_paths, test_labels = [], []

with open(split_file, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)

    for row in reader:
        image_path = str(ROOT / row["image_path"])
        label = CLASS_NAMES.index(row["label"])

        if row["split"] == "train":
            train_paths.append(image_path)
            train_labels.append(label)
        elif row["split"] == "validation":
            val_paths.append(image_path)
            val_labels.append(label)
        elif row["split"] == "test":
            test_paths.append(image_path)
            test_labels.append(label)
        else:
            raise ValueError(f"Unknown split: {row['split']}")

# Check that all images in the saved split still exist
all_paths = train_paths + val_paths + test_paths

missing_files = [p for p in all_paths if not Path(p).is_file()]

if missing_files:
    raise FileNotFoundError(
        f"{len(missing_files)} dataset images are missing. "
        f"First missing file: {missing_files[0]}"
    )

# Ensure no image path appears in multiple splits
assert len(all_paths) == len(set(all_paths)), \
    "Duplicate image paths found across dataset splits!"

print("Dataset split verification passed!")

print("Loaded identical dataset splits from:", split_file)


print("Training images:", len(train_paths))
print("Validation images:", len(val_paths))
print("Test images:", len(test_paths))

# Save split information for reproducibility
with open(OUTPUT_DIR / "split_info.json", "w") as f:
    json.dump({
        "class_names": CLASS_NAMES,
        "train_count": len(train_paths),
        "validation_count": len(val_paths),
        "test_count": len(test_paths),
        "seed": SEED,
        "split_type": "provisional_image_level"
    }, f, indent=4)


def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)

    # EfficientNetB0 expects pixel values in [0, 255]
    image = tf.cast(image, tf.float32)

    return image, label


def make_dataset(image_paths, image_labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices(
        (image_paths, image_labels)
    )

    if training:
        ds = ds.shuffle(
            buffer_size=len(image_paths),
            seed=SEED
        )

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


train_ds = make_dataset(train_paths, train_labels, True)
val_ds = make_dataset(val_paths, val_labels)

# Build our EfficientNetB0 classifier
model = build_model()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(OUTPUT_DIR / "best_model.keras"),
        monitor="val_loss",
        save_best_only=True
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.CSVLogger(
        str(OUTPUT_DIR / "training_history.csv")
    )
]

print("\nStarting training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

print("\nTraining completed!")
print("Best model saved in:", OUTPUT_DIR)
print("Test set reserved for later evaluation.")
