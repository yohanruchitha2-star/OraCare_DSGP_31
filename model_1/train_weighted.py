from sklearn.utils.class_weight import compute_class_weight
import numpy as np

from pathlib import Path
import json

import tensorflow as tf
from model import build_model, CLASS_NAMES

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "suitable"
OUTPUT_DIR = ROOT / "trained_models_weighted_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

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

# Temporary image-level split for experimentation
from sklearn.model_selection import train_test_split

train_paths, temp_paths, train_labels, temp_labels = (
    train_test_split(
        paths,
        labels,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )
)

val_paths, test_paths, val_labels, test_labels = (
    train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_labels
    )
)

print("Training images:", len(train_paths))
print("Validation images:", len(val_paths))
print("Test images:", len(test_paths))


# Save exact image assignments for reproducibility
import csv

split_file = OUTPUT_DIR / "dataset_splits.csv"

with open(split_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "label", "split"])

    for split_name, split_paths, split_labels in [
        ("train", train_paths, train_labels),
        ("validation", val_paths, val_labels),
        ("test", test_paths, test_labels),
    ]:
        for path, label in zip(split_paths, split_labels):
            writer.writerow([
                str(Path(path).relative_to(ROOT)),
                CLASS_NAMES[label],
                split_name
            ])

print("Dataset splits saved:", split_file)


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

# Calculate balanced class weights
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=np.array(train_labels)
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

print("Class weights:", class_weights)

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
    callbacks=callbacks,
    class_weight=class_weights
)

print("\nTraining completed!")
print(f"Best model saved in {OUTPUT_DIR}")
print("Test set reserved for later evaluation.")