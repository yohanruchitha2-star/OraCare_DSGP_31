
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from model import CLASS_NAMES

ROOT = Path(__file__).resolve().parent
SPLIT_FILE = ROOT / "dataset_split_v3.csv"
OUTPUT_DIR = ROOT / "evaluation_v3"

OUTPUT_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

MODELS = {
    "CNN V3":
        "trained_models_cnn_v3",

    "EfficientNetB0 Baseline V3":
        "trained_models_baseline_v3",

    "Weighted EfficientNetB0 V3":
        "trained_models_weighted_v3",

    "Fine-tuned EfficientNetB0 V3":
        "trained_models_finetuned_v3"
}

# Verify dataset split
df = pd.read_csv(SPLIT_FILE)

assert len(df) == 6555
assert df["image_path"].is_unique

assert (
    df.groupby("group_id")["split"]
    .nunique().max() == 1
)

assert (
    df.dropna(subset=["patient_group"])
    .groupby("patient_group")["split"]
    .nunique().max() == 1
)

split_hash = hashlib.sha256(
    SPLIT_FILE.read_bytes()
).hexdigest()

# Evaluate validation data only
val = df[df["split"] == "validation"].copy()

assert len(val) == 937

paths = [
    str(ROOT / path)
    for path in val["image_path"]
]

y_true = np.array([
    CLASS_NAMES.index(label)
    for label in val["label"]
])

assert all(Path(p).is_file() for p in paths)

print("Validation images:", len(val))
print("Class order:", CLASS_NAMES)
print("Known patient overlap: 0")
print("Test set remains reserved.")


def load_image(path):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        IMG_SIZE
    )

    return tf.cast(image, tf.float32)


dataset = tf.data.Dataset.from_tensor_slices(
    paths
)

dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.batch(BATCH_SIZE)
dataset = dataset.prefetch(tf.data.AUTOTUNE)

results = []

for model_name, folder in MODELS.items():

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    model_dir = ROOT / folder
    model_path = model_dir / "best_model.keras"

    # Verify model used the same split
    with open(
        model_dir / "split_info.json",
        encoding="utf-8"
    ) as f:
        info = json.load(f)

    assert info["split_sha256"] == split_hash
    assert info["class_names"] == CLASS_NAMES

    tf.keras.backend.clear_session()

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    probabilities = model.predict(
        dataset,
        verbose=1
    )

    assert probabilities.shape == (
        len(val), len(CLASS_NAMES)
    )

    assert np.isfinite(probabilities).all()

    y_pred = np.argmax(
        probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2]
    )

    print("\nAccuracy:", round(accuracy, 4))

    print("\nClassification report:")

    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    print("\nConfusion matrix:")
    print(cm)

    results.append({
        "model": model_name,
        "accuracy": accuracy,
        "cancer_precision":
            report["cancer"]["precision"],
        "cancer_recall":
            report["cancer"]["recall"],
        "cancer_f1":
            report["cancer"]["f1-score"],
        "not_cancer_precision":
            report["not_cancer"]["precision"],
        "not_cancer_recall":
            report["not_cancer"]["recall"],
        "not_cancer_f1":
            report["not_cancer"]["f1-score"],
        "opmd_precision":
            report["opmd"]["precision"],
        "opmd_recall":
            report["opmd"]["recall"],
        "opmd_f1":
            report["opmd"]["f1-score"],
        "macro_f1":
            report["macro avg"]["f1-score"],
        "weighted_f1":
            report["weighted avg"]["f1-score"]
    })

    pd.DataFrame(
        report
    ).transpose().to_csv(
        OUTPUT_DIR /
        f"{folder}_classification_report.csv"
    )

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        OUTPUT_DIR /
        f"{folder}_confusion_matrix.csv"
    )

    del model

# Save comparison
comparison = pd.DataFrame(results)

comparison.to_csv(
    OUTPUT_DIR / "model_comparison_v3.csv",
    index=False
)

print("\n=== FINAL VALIDATION COMPARISON ===")

print(
    comparison[[
        "model",
        "accuracy",
        "cancer_precision",
        "cancer_recall",
        "opmd_precision",
        "opmd_recall",
        "macro_f1"
    ]].round(4).to_string(index=False)
)

print("\nResults saved in:", OUTPUT_DIR)
print("Model comparison completed.")
print("Test set has not been evaluated.")
