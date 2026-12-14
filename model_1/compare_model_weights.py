
from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent

model_paths = {
    "baseline": ROOT / "trained_models" / "best_model.keras",
    "weighted": ROOT / "trained_models_weighted" / "best_model.keras",
    "finetuned": ROOT / "trained_models_finetuned" / "best_model.keras",
}

models = {}

for name, path in model_paths.items():
    print(f"Loading {name}...")
    models[name] = tf.keras.models.load_model(
        path, compile=False
    )

for first, second in [
    ("baseline", "weighted"),
    ("weighted", "finetuned"),
    ("baseline", "finetuned"),
]:
    weights_a = models[first].get_weights()
    weights_b = models[second].get_weights()

    if len(weights_a) != len(weights_b):
        print(f"{first} vs {second}: Different weight structures")
        continue

    identical = all(
        np.array_equal(a, b)
        for a, b in zip(weights_a, weights_b)
    )

    print(
        f"{first} vs {second}: "
        f"{'IDENTICAL weights' if identical else 'DIFFERENT weights'}"
    )
