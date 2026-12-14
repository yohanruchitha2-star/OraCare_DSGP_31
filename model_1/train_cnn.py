from pathlib import Path
import csv
import json

import tensorflow as tf
from model_cnn import build_cnn_model, CLASS_NAMES

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "trained_models_cnn"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

OUTPUT_DIR.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# Load the same dataset split used by EfficientNetB0
split_file = (
    ROOT
    / "trained_models_weighted_v2"
    / "dataset_splits.csv"
)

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
            raise ValueError(
                f"Unknown split: {row['split']}"
            )

# Verify dataset counts
assert len(train_paths) == 4596
assert len(val_paths) == 985
assert len(test_paths) == 986

all_paths = train_paths + val_paths + test_paths

missing_files = [
    p for p in all_paths
    if not Path(p).is_file()
]

if missing_files:
    raise FileNotFoundError(
        f"{len(missing_files)} images are missing. "
        f"First missing file: {missing_files[0]}"
    )

assert len(all_paths) == len(set(all_paths)), \
    "Duplicate image paths found!"

print("Dataset split verification passed!")
print("Total images:", len(all_paths))
print("Class order:", CLASS_NAMES)
print("Training images:", len(train_paths))
print("Validation images:", len(val_paths))
print("Test images:", len(test_paths))

# Save experiment information
with open(OUTPUT_DIR / "split_info.json", "w") as f:
    json.dump({
        "model": "Basic CNN",
        "class_names": CLASS_NAMES,
        "train_count": len(train_paths),
        "validation_count": len(val_paths),
        "test_count": len(test_paths),
        "seed": SEED,
        "split_type": "provisional_image_level",
        "split_manifest": str(split_file.relative_to(ROOT)),
        "class_weighting": False,
        "pretrained_weights": False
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
    image = tf.cast(image, tf.float32)

    # Rescaling is already included inside model_cnn.py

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


train_ds = make_dataset(
    train_paths,
    train_labels,
    True
)

val_ds = make_dataset(
    val_paths,
    val_labels
)

# Build the basic CNN
model = build_cnn_model()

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

print("\nStarting basic CNN training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

print("\nTraining completed!")
print("Best CNN model saved in:", OUTPUT_DIR)
print("Test set reserved for later evaluation.")
