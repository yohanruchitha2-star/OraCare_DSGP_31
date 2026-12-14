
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
MODEL_PATH = ROOT / "trained_models_weighted" / "best_model.keras"
DATA_DIR = ROOT / "suitable"
ROOT / "trained_models_weighted" / "best_model.keras"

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

_, test_paths, _, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_labels
)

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

print("Evaluating test images...")
probabilities = model.predict(test_ds, verbose=1)
predictions = np.argmax(probabilities, axis=1)

print("\nTEST ACCURACY:")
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
