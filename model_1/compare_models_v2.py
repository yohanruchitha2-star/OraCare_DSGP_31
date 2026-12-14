from pathlib import Path
import csv

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

from model import CLASS_NAMES

ROOT = Path(__file__).resolve().parent

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

SPLIT_FILE = (
    ROOT
    / "trained_models_weighted_v2"
    / "dataset_splits.csv"
)




MODELS = {
    "Basic CNN":
        ROOT / "trained_models_cnn" / "best_model.keras",

    "Baseline V2":
        ROOT / "trained_models_baseline_v2" / "best_model.keras",

    "Weighted V2":
        ROOT / "trained_models_weighted_v2" / "best_model.keras",

    "Fine-tuned V2":
        ROOT / "trained_models_finetuned_v2" / "best_model.keras"
}



# Load the saved validation split
val_paths = []
val_labels = []

with open(SPLIT_FILE, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)

    for row in reader:
        if row["split"] == "validation":
            val_paths.append(
                str(ROOT / row["image_path"])
            )

            val_labels.append(
                CLASS_NAMES.index(row["label"])
            )

assert len(val_paths) == 985

print("Validation images:", len(val_paths))
print("Class order:", CLASS_NAMES)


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


val_ds = tf.data.Dataset.from_tensor_slices(
    (val_paths, val_labels)
)

val_ds = val_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

val_ds = val_ds.batch(BATCH_SIZE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

y_true = np.array(val_labels)
class_indices = list(range(len(CLASS_NAMES)))

# Evaluate both models
for model_name, model_path in MODELS.items():

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    probabilities = model.predict(
        val_ds,
        verbose=1
    )

    y_pred = np.argmax(probabilities, axis=1)

    print("\nValidation accuracy:")
    print(accuracy_score(y_true, y_pred))

    print("\nMacro F1-score:")
    print(
        f1_score(
            y_true,
            y_pred,
            labels=class_indices,
            average="macro",
            zero_division=0
        )
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=class_indices,
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0
        )
    )

    print("\nConfusion matrix:")
    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=class_indices
        )
    )

    del model
    tf.keras.backend.clear_session()

print("\nModel comparison completed!")
