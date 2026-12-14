
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from model import CLASS_NAMES

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT / "trained_models_finetuned_v3"

MODEL_PATH = (
    ROOT
    / "trained_models_weighted_v3"
    / "best_model.keras"
)

SPLIT_FILE = ROOT / "dataset_split_v3.csv"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42
LEARNING_RATE = 0.00001

tf.keras.utils.set_random_seed(SEED)

# Verify source model
if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        "Weighted V3 model not found!"
    )

# Verify dataset split matches weighted training
split_hash = hashlib.sha256(
    SPLIT_FILE.read_bytes()
).hexdigest()

with open(
    MODEL_PATH.parent / "split_info.json",
    encoding="utf-8"
) as f:
    source_info = json.load(f)

assert source_info["split_sha256"] == split_hash
assert source_info["class_names"] == CLASS_NAMES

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

# Check missing images
missing = sum(
    not (ROOT / path).is_file()
    for path in df["image_path"]
)

if missing:
    raise FileNotFoundError(
        f"{missing} images are missing."
    )

print("\n=== FINE-TUNED EFFICIENTNETB0 V3 ===")

print("Total images:", len(df))
print("Training images:", len(train))
print("Validation images:", len(val))
print("Test images:", len(test))
print("Class order:", CLASS_NAMES)
print("Group overlap: 0")
print("Known patient overlap: 0")
print("Source model split verification passed!")

# Calculate class weights from training data only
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
    print(CLASS_NAMES[i], round(weight, 4))


# Image preprocessing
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

# Load weighted V3 checkpoint
print("\nLoading Weighted V3 model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# Locate EfficientNetB0 backbone
base_model = None

for layer in model.layers:

    if "efficientnet" in layer.name.lower():
        base_model = layer
        break

if base_model is None:
    raise ValueError(
        "EfficientNet backbone not found!"
    )

print("Backbone found:", base_model.name)

# Enable backbone fine-tuning
base_model.trainable = True

# Freeze all backbone layers initially
for layer in base_model.layers:
    layer.trainable = False

# Unfreeze last 30 layers except BatchNorm
for layer in base_model.layers[-30:]:

    if not isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = True

trainable_backbone_layers = sum(
    layer.trainable
    for layer in base_model.layers
)

assert all(
    not layer.trainable
    for layer in base_model.layers
    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    )
)

print(
    "Trainable backbone layers:",
    trainable_backbone_layers
)

# Recompile with a lower learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Prevent accidental overwriting
OUTPUT_DIR.mkdir(exist_ok=False)

# Save experiment configuration
with open(
    OUTPUT_DIR / "split_info.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "model": "Fine-tuned EfficientNetB0 V3",
        "class_names": CLASS_NAMES,
        "train_count": len(train),
        "validation_count": len(val),
        "test_count": len(test),
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "max_epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "class_weighting": True,
        "class_weights": class_weights,
        "unfreeze_last_layers": 30,
        "batch_normalization_frozen": True,
        "trainable_backbone_layers":
            trainable_backbone_layers,
        "split_type": "group_aware",
        "split_manifest": SPLIT_FILE.name,
        "split_sha256": split_hash,
        "source_model":
            str(MODEL_PATH.relative_to(ROOT)),
        "source_model_sha256":
            hashlib.sha256(
                MODEL_PATH.read_bytes()
            ).hexdigest(),
        "preprocessing": "prepared_224x224_rgb"
    }, f, indent=4)

# Training callbacks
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

# Start fine-tuning
print("\nStarting EfficientNetB0 V3 fine-tuning...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    shuffle=False
)

print("\n=== FINE-TUNING COMPLETED ===")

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
