
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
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
    / "trained_models_finetuned_v3"
    / "best_model.keras"
)

SPLIT_FILE = ROOT / "dataset_split_v3.csv"

OUTPUT_DIR = ROOT / "final_evaluation_v3"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# Verify selected model and dataset
assert MODEL_PATH.is_file()
assert SPLIT_FILE.is_file()

split_hash = hashlib.sha256(
    SPLIT_FILE.read_bytes()
).hexdigest()

model_hash = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

with open(
    MODEL_PATH.parent / "split_info.json",
    encoding="utf-8"
) as f:
    model_info = json.load(f)

assert model_info["split_sha256"] == split_hash
assert model_info["class_names"] == CLASS_NAMES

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

# Load reserved test set
test = df[df["split"] == "test"].copy()
test = test.reset_index(drop=True)

assert len(test) == 937

test_paths = [
    str(ROOT / path)
    for path in test["image_path"]
]

y_true = np.array([
    CLASS_NAMES.index(label)
    for label in test["label"]
])

assert all(
    Path(path).is_file()
    for path in test_paths
)

print("\n=== TEST DATASET VERIFICATION ===")

print("Test images:", len(test))
print("Class order:", CLASS_NAMES)
print("Group overlap: 0")
print("Known patient overlap: 0")
print("Model split verification passed!")

print("\nTest class distribution:")

print(test["label"].value_counts())

print("\nTest dataset distribution:")

print(test["dataset"].value_counts())

# Prevent overwriting previous evaluation
OUTPUT_DIR.mkdir(exist_ok=False)


# Image preprocessing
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


# Create test dataset without shuffling
test_ds = tf.data.Dataset.from_tensor_slices(
    test_paths
)

test_ds = test_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.batch(BATCH_SIZE)
test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

# Load selected model
print("\nLoading Fine-tuned EfficientNetB0 V3...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# Generate predictions
print("\nEvaluating reserved test images...")

probabilities = model.predict(
    test_ds,
    verbose=1
)

assert probabilities.shape == (
    len(test), len(CLASS_NAMES)
)

assert np.isfinite(probabilities).all()
assert np.all(probabilities >= 0)
assert np.all(probabilities <= 1)

assert np.allclose(
    probabilities.sum(axis=1),
    1.0,
    atol=1e-5
)

y_pred = np.argmax(
    probabilities,
    axis=1
)

class_indices = list(
    range(len(CLASS_NAMES))
)

# Overall evaluation metrics
accuracy = accuracy_score(
    y_true,
    y_pred
)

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

correct = int(np.sum(y_true == y_pred))
incorrect = int(np.sum(y_true != y_pred))

# Display final results
print("\n" + "=" * 60)
print("FINAL V3 MODEL TEST RESULTS")
print("=" * 60)

print("\nModel: Fine-tuned EfficientNetB0 V3")

print(f"\nTest accuracy: {accuracy:.4%}")
print(f"Macro F1-score: {macro_f1:.4%}")
print(f"Weighted F1-score: {weighted_f1:.4%}")

print("\nClassification report:")
print(report)

print("\nConfusion matrix:")
print(cm)

print("\nCorrect predictions:", correct)
print("Incorrect predictions:", incorrect)

# Cancer-specific errors
cancer_index = CLASS_NAMES.index("cancer")
not_cancer_index = CLASS_NAMES.index("not_cancer")
opmd_index = CLASS_NAMES.index("opmd")

missed_cancers = int(
    cm[cancer_index].sum()
    - cm[cancer_index, cancer_index]
)

cancer_as_not_cancer = int(
    cm[cancer_index, not_cancer_index]
)

opmd_as_not_cancer = int(
    cm[opmd_index, not_cancer_index]
)

print("\n=== IMPORTANT CLASSIFICATION ERRORS ===")

print("Missed cancer images:", missed_cancers)

print(
    "Cancer predicted as not_cancer:",
    cancer_as_not_cancer
)

print(
    "OPMD predicted as not_cancer:",
    opmd_as_not_cancer
)

# Evaluate performance by dataset
dataset_results = []

print("\n=== PERFORMANCE BY DATASET ===")

for source in sorted(test["dataset"].unique()):

    mask = test["dataset"].eq(source).to_numpy()

    source_true = y_true[mask]
    source_pred = y_pred[mask]

    source_accuracy = accuracy_score(
        source_true,
        source_pred
    )

    present_classes = np.unique(source_true)

    source_macro_f1 = f1_score(
        source_true,
        source_pred,
        labels=present_classes,
        average="macro",
        zero_division=0
    )

    row = {
        "dataset": source,
        "test_images": int(mask.sum()),
        "correct_predictions": int(
            np.sum(source_true == source_pred)
        ),
        "accuracy": float(source_accuracy),
        "macro_f1_present_classes":
            float(source_macro_f1)
    }

    # Calculate class recall by dataset
    for i, name in enumerate(CLASS_NAMES):

        actual_mask = source_true == i
        support = int(actual_mask.sum())

        row[f"{name}_support"] = support

        row[f"{name}_recall"] = (
            float(
                np.mean(
                    source_pred[actual_mask] == i
                )
            )
            if support > 0
            else None
        )

    dataset_results.append(row)

dataset_comparison = pd.DataFrame(
    dataset_results
)

print(
    dataset_comparison.round(4)
    .to_string(index=False)
)

# Descriptive confidence analysis
confidence = np.max(
    probabilities,
    axis=1
)

high_confidence = confidence >= 0.90

high_confidence_errors = (
    high_confidence & (y_true != y_pred)
)

high_confidence_missed_cancers = (
    high_confidence_errors
    & (y_true == cancer_index)
)

confidence_results = {
    "mean_max_softmax":
        float(confidence.mean()),
    "predictions_at_least_90_percent":
        int(high_confidence.sum()),
    "incorrect_at_least_90_percent":
        int(high_confidence_errors.sum()),
    "missed_cancers_at_least_90_percent":
        int(high_confidence_missed_cancers.sum())
}

print("\n=== CONFIDENCE ANALYSIS ===")

for key, value in confidence_results.items():
    print(key, ":", value)

print(
    "Softmax scores are not calibrated "
    "clinical probabilities."
)

# Save final evaluation metrics
results = {
    "model": "Fine-tuned EfficientNetB0 V3",
    "model_path": str(
        MODEL_PATH.relative_to(ROOT)
    ),
    "model_sha256": model_hash,
    "split_manifest": SPLIT_FILE.name,
    "split_sha256": split_hash,
    "test_images": len(test),
    "class_names": CLASS_NAMES,
    "test_accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "correct_predictions": correct,
    "incorrect_predictions": incorrect,
    "missed_cancers": missed_cancers,
    "cancer_as_not_cancer":
        cancer_as_not_cancer,
    "opmd_as_not_cancer":
        opmd_as_not_cancer,
    "classification_report": report_dict,
    "confusion_matrix": cm.tolist(),
    "dataset_results": dataset_results,
    "confidence_analysis": confidence_results,
    "limitations": [
        "Patient independence outside UOP is unverified.",
        "Near-duplicate detection may be incomplete.",
        "Prepared images may contain aspect-ratio distortion.",
        "No independent external clinical validation.",
        "Images were previously available during V2 development.",
        "Softmax scores are not clinically calibrated."
    ]
}

with open(
    OUTPUT_DIR / "test_results.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4,
        allow_nan=False
    )

# Save classification report
with open(
    OUTPUT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("FINAL V3 MODEL TEST RESULTS\n\n")

    f.write(
        f"Test accuracy: {accuracy:.4%}\n"
    )

    f.write(
        f"Macro F1-score: {macro_f1:.4%}\n"
    )

    f.write(
        f"Weighted F1-score: {weighted_f1:.4%}\n\n"
    )

    f.write(report)

    f.write("\nConfusion matrix:\n")
    f.write(str(cm))

    f.write("\n\nPerformance by dataset:\n")

    f.write(
        dataset_comparison.round(4)
        .to_string(index=False)
    )

# Save confusion matrix
pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)

# Save dataset-level performance
dataset_comparison.to_csv(
    OUTPUT_DIR / "dataset_performance.csv",
    index=False
)

# Save individual predictions locally
predictions = test[[
    "image_path",
    "dataset",
    "label"
]].copy()

predictions = predictions.rename(
    columns={"label": "actual_label"}
)

predictions["predicted_label"] = [
    CLASS_NAMES[i]
    for i in y_pred
]

predictions["confidence"] = confidence

for i, name in enumerate(CLASS_NAMES):

    predictions[f"{name}_score"] = (
        probabilities[:, i]
    )

predictions["correct"] = y_true == y_pred

predictions.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

print("\nFinal V3 evaluation completed!")
print("Results saved in:", OUTPUT_DIR)
print("No model weights were modified.")
print("Keep individual image predictions private.")
