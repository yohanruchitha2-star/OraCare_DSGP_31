
from pathlib import Path
import csv
import json

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from model import CLASS_NAMES

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT
    / "trained_models_finetuned_v2"
    / "best_model.keras"
)

SPLIT_FILE = (
    ROOT
    / "trained_models_weighted_v2"
    / "dataset_splits.csv"
)

OUTPUT_DIR = ROOT / "final_evaluation"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

OUTPUT_DIR.mkdir(exist_ok=True)

# Load the saved test split
test_paths = []
test_labels = []

with open(SPLIT_FILE, newline="", encoding="utf-8") as f:

    for row in csv.DictReader(f):

        if row["split"] == "test":

            test_paths.append(
                str(ROOT / row["image_path"])
            )

            test_labels.append(
                CLASS_NAMES.index(row["label"])
            )

# Verify test data
assert len(test_paths) == 986
assert len(test_paths) == len(set(test_paths))

missing_files = [
    p for p in test_paths
    if not Path(p).is_file()
]

if missing_files:
    raise FileNotFoundError(
        f"Missing test images: {len(missing_files)}"
    )

print("Test dataset verification passed!")
print("Test images:", len(test_paths))
print("Class order:", CLASS_NAMES)

print("\nTest class distribution:")

for i, name in enumerate(CLASS_NAMES):
    print(name, ":", test_labels.count(i))


# Image preprocessing
def load_image(path, label):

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

    image = tf.cast(image, tf.float32)

    return image, label


# Create test dataset without shuffling
test_ds = tf.data.Dataset.from_tensor_slices(
    (test_paths, test_labels)
)

test_ds = test_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.batch(BATCH_SIZE)
test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

# Load selected final model
print("\nLoading final model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# Generate predictions
print("\nEvaluating final model...")

probabilities = model.predict(
    test_ds,
    verbose=1
)

y_true = np.array(test_labels)
y_pred = np.argmax(probabilities, axis=1)

class_indices = list(range(len(CLASS_NAMES)))

# Calculate evaluation metrics
accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=class_indices,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true,
    y_pred,
    labels=class_indices,
    average="weighted",
    zero_division=0
)

report = classification_report(
    y_true,
    y_pred,
    labels=class_indices,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)

report_dict = classification_report(
    y_true,
    y_pred,
    labels=class_indices,
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=class_indices
)

# Display final results
print("\n" + "=" * 60)
print("FINAL MODEL TEST RESULTS")
print("=" * 60)

print("\nModel: Fine-tuned EfficientNetB0 V2")

print("\nTest accuracy:")
print(accuracy)

print("\nMacro F1-score:")
print(macro_f1)

print("\nWeighted F1-score:")
print(weighted_f1)

print("\nClassification report:")
print(report)

print("\nConfusion matrix:")
print(cm)

print("\nCorrect predictions:", int(np.sum(y_true == y_pred)))
print("Incorrect predictions:", int(np.sum(y_true != y_pred)))

# Save evaluation metrics
results = {
    "model": "Fine-tuned EfficientNetB0 V2",
    "model_path": str(MODEL_PATH.relative_to(ROOT)),
    "split_manifest": str(SPLIT_FILE.relative_to(ROOT)),
    "test_images": len(test_paths),
    "class_names": CLASS_NAMES,
    "test_accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "classification_report": report_dict,
    "confusion_matrix": cm.tolist()
}

with open(
    OUTPUT_DIR / "test_results.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(results, f, indent=4)

# Save readable classification report
with open(
    OUTPUT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("FINAL MODEL TEST RESULTS\n\n")
    f.write("Model: Fine-tuned EfficientNetB0 V2\n")
    f.write(f"Test accuracy: {accuracy:.4f}\n")
    f.write(f"Macro F1-score: {macro_f1:.4f}\n\n")
    f.write(report)
    f.write("\nConfusion matrix:\n")
    f.write(str(cm))

# Save confusion matrix
with open(
    OUTPUT_DIR / "confusion_matrix.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow(
        ["Actual / Predicted"] + CLASS_NAMES
    )

    for name, row in zip(CLASS_NAMES, cm):
        writer.writerow([name] + row.tolist())

# Save individual image predictions
with open(
    OUTPUT_DIR / "test_predictions.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "image_path",
        "actual_label",
        "predicted_label",
        "confidence",
        "cancer_probability",
        "not_cancer_probability",
        "opmd_probability",
        "correct"
    ])

    for i in range(len(test_paths)):

        writer.writerow([
            str(Path(test_paths[i]).relative_to(ROOT)),
            CLASS_NAMES[y_true[i]],
            CLASS_NAMES[y_pred[i]],
            float(np.max(probabilities[i])),
            float(probabilities[i][0]),
            float(probabilities[i][1]),
            float(probabilities[i][2]),
            bool(y_true[i] == y_pred[i])
        ])

print("\nFinal evaluation completed!")
print("Results saved in:", OUTPUT_DIR)
