
from pathlib import Path
import csv
import json

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from model import CLASS_NAMES

ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = ROOT / "trained_models_finetuned_v2"

MODEL_PATH = (
    ROOT
    / "trained_models_weighted_v2"
    / "best_model.keras"
)

SPLIT_FILE = (
    ROOT
    / "trained_models_weighted_v2"
    / "dataset_splits.csv"
)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42
LEARNING_RATE = 0.00001

OUTPUT_DIR.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# Load the verified dataset split
train_paths, train_labels = [], []
val_paths, val_labels = [], []
test_paths, test_labels = [], []

with open(SPLIT_FILE, newline="", encoding="utf-8") as f:

    for row in csv.DictReader(f):

        path = str(ROOT / row["image_path"])
        label = CLASS_NAMES.index(row["label"])

        if row["split"] == "train":
            train_paths.append(path)
            train_labels.append(label)

        elif row["split"] == "validation":
            val_paths.append(path)
            val_labels.append(label)

        elif row["split"] == "test":
            test_paths.append(path)
            test_labels.append(label)

        else:
            raise ValueError(
                f"Unknown split: {row['split']}"
            )

# Verify dataset
assert len(train_paths) == 4596
assert len(val_paths) == 985
assert len(test_paths) == 986

all_paths = train_paths + val_paths + test_paths

assert len(all_paths) == len(set(all_paths))

missing_files = [
    p for p in all_paths
    if not Path(p).is_file()
]

if missing_files:
    raise FileNotFoundError(
        f"Missing images: {len(missing_files)}"
    )

print("Dataset split verification passed!")
print("Training images:", len(train_paths))
print("Validation images:", len(val_paths))
print("Test images:", len(test_paths))
print("Class order:", CLASS_NAMES)

# Calculate class weights using training data only
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=np.array(train_labels)
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

print("\nClass weights:", class_weights)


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


def make_dataset(paths, labels, training=False):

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


train_ds = make_dataset(
    train_paths,
    train_labels,
    training=True
)

val_ds = make_dataset(
    val_paths,
    val_labels
)

# Load verified weighted model
print("\nLoading Weighted V2 model...")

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

# Enable fine-tuning
base_model.trainable = True

# Freeze all backbone layers initially
for layer in base_model.layers:
    layer.trainable = False

# Unfreeze the last 30 layers,
# except Batch Normalization layers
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

print(
    "Trainable backbone layers:",
    trainable_backbone_layers
)

# Recompile after changing trainable layers
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Save experiment details
with open(
    OUTPUT_DIR / "split_info.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "model": "Fine-tuned EfficientNetB0 V2",
        "class_names": CLASS_NAMES,
        "train_count": len(train_paths),
        "validation_count": len(val_paths),
        "test_count": len(test_paths),
        "seed": SEED,
        "learning_rate": LEARNING_RATE,
        "class_weights": class_weights,
        "unfreeze_last_layers": 30,
        "batch_normalization_frozen": True,
        "trainable_backbone_layers":
            trainable_backbone_layers,
        "split_manifest":
            str(SPLIT_FILE.relative_to(ROOT)),
        "source_model":
            str(MODEL_PATH.relative_to(ROOT))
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
    )
]

# Fine-tune the model
print("\nStarting fine-tuning V2...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

print("\nFine-tuning completed!")
print("Best model saved in:", OUTPUT_DIR)
print("Test set reserved for later evaluation.")
