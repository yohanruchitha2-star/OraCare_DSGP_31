
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from model import build_model, CLASS_NAMES

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "trained_models_weighted_v3"
SPLIT_FILE = ROOT / "dataset_split_v3.csv"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

tf.keras.utils.set_random_seed(SEED)

# Load corrected dataset split
df = pd.read_csv(SPLIT_FILE)

assert len(df) == 6555
assert df["image_path"].is_unique
assert set(df["label"]) == set(CLASS_NAMES)

assert (
    df.groupby("group_id")["split"]
    .nunique().max() == 1
)

assert (
    df.dropna(subset=["patient_group"])
    .groupby("patient_group")["split"]
    .nunique().max() == 1
)

train = df[df["split"] == "train"].copy()
val = df[df["split"] == "validation"].copy()
test = df[df["split"] == "test"].copy()

assert len(train) == 4681
assert len(val) == 937
assert len(test) == 937

missing = sum(
    not (ROOT / path).is_file()
    for path in df["image_path"]
)

if missing:
    raise FileNotFoundError(
        f"{missing} images are missing."
    )

print("\n=== WEIGHTED EFFICIENTNETB0 V3 ===")

print("Total images:", len(df))
print("Training images:", len(train))
print("Validation images:", len(val))
print("Test images:", len(test))
print("Class order:", CLASS_NAMES)
print("Group overlap: 0")
print("Known patient overlap: 0")

# Calculate class weights using training data only
train_labels = np.array([
    CLASS_NAMES.index(label)
    for label in train["label"]
])

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=train_labels
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

print("\n=== CLASS WEIGHTS ===")

for i, weight in class_weights.items():
    print(
        CLASS_NAMES[i],
        round(weight, 4)
    )

# Prevent accidental overwriting
OUTPUT_DIR.mkdir(exist_ok=False)

# Save experiment configuration
with open(
    OUTPUT_DIR / "split_info.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "model": "Weighted EfficientNetB0 V3",
        "class_names": CLASS_NAMES,
        "train_count": len(train),
        "validation_count": len(val),
        "test_count": len(test),
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "max_epochs": EPOCHS,
        "split_type": "group_aware",
        "split_manifest": SPLIT_FILE.name,
        "split_sha256": hashlib.sha256(
            SPLIT_FILE.read_bytes()
        ).hexdigest(),
        "class_weighting": True,
        "class_weights": class_weights,
        "pretrained_weights": "imagenet",
        "backbone_trainable": False,
        "preprocessing": "prepared_224x224_rgb"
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

    return image, label


def make_dataset(frame, training=False):

    paths = [
        str(ROOT / path)
        for path in frame["image_path"]
    ]

    labels = [
        CLASS_NAMES.index(label)
        for label in frame["label"]
    ]

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        ds = ds.shuffle(
            buffer_size=len(paths),
            seed=SEED
        )

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


train_ds = make_dataset(train, training=True)
val_ds = make_dataset(val)

# Initialize fresh EfficientNetB0
model = build_model()

model.summary()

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
    ),

    tf.keras.callbacks.TerminateOnNaN()

]

print("\nStarting weighted EfficientNetB0 V3 training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights,
    shuffle=False
)

print("\n=== TRAINING COMPLETED ===")

print("Epochs completed:", len(history.epoch))

print(
    "Highest validation accuracy:",
    max(history.history["val_accuracy"])
)

print(
    "Lowest validation loss:",
    min(history.history["val_loss"])
)

print("Best model saved in:", OUTPUT_DIR)
print("Test set reserved for final evaluation.")
