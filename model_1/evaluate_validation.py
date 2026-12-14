
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)
from model import CLASS_NAMES

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "suitable"
MODEL_PATH = ROOT / "trained_models_finetuned" / "best_model.keras"

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# Reconstruct the original split
paths = []
labels = []

for source in DATA_DIR.iterdir():
    if not source.is_dir():
        continue

    for label_index, class_name in enumerate(CLASS_NAMES):
        folder = source / class_name

        if not folder.exists():
            continue

        for file in folder.rglob("*"):
            if file.is_file() and file.suffix.lower() in {
                ".jpg", ".jpeg", ".png"
            }:
                paths.append(str(file))
                labels.append(label_index)


_, temp_paths, _, temp_labels = train_test_split(
    paths,
    labels,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

val_paths, _, val_labels, _ = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_labels
)

# Use validation images for evaluation
test_paths = val_paths
test_labels = val_labels

print("Validation images:", len(val_paths))

import csv

split_file = ROOT / "validation_split_finetuned.csv"

with open(split_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "label"])

    for path, label in zip(val_paths, val_labels):
        writer.writerow([
            str(Path(path).relative_to(ROOT)),
            CLASS_NAMES[label]
        ])

print("Validation image list saved:", split_file)

def load_image(path):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    return tf.cast(image, tf.float32)

test_ds = tf.data.Dataset.from_tensor_slices(test_paths)
test_ds = test_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)
test_ds = test_ds.batch(BATCH_SIZE)

print("Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Evaluating validation images...")
probabilities = model.predict(test_ds, verbose=1)
predictions = np.argmax(probabilities, axis=1)

print("Loaded checkpoint:", MODEL_PATH.resolve())
print("First 20 predictions:", predictions[:20].tolist())

print("\nVALIDATION ACCURACY:")
print(accuracy_score(test_labels, predictions))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    test_labels,
    predictions,
    labels=list(range(len(CLASS_NAMES))),
    target_names=CLASS_NAMES,
    zero_division=0
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(
    test_labels,
    predictions,
    labels=list(range(len(CLASS_NAMES)))
))

print("\nClass order:", CLASS_NAMES)
