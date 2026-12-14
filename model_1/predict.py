
from pathlib import Path
import argparse
import json

import numpy as np
import tensorflow as tf

from model import CLASS_NAMES

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT
    / "trained_models_finetuned_v3"
    / "best_model.keras"
)

MODEL_NAME = "Fine-tuned EfficientNetB0 V3"

IMG_SIZE = (224, 224)

DISCLAIMER = (
    "For supervised research demonstration only. "
    "This output is not a medical diagnosis. "
    "Model scores are not clinical probabilities. "
    "A not_cancer prediction does not rule out cancer."
)

# Load the selected model once
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)


def preprocess_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            "Image file not found."
        )

    image = tf.io.read_file(str(image_path))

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

    image = tf.expand_dims(image, axis=0)

    return image


def predict_image(image_path):

    image = preprocess_image(image_path)

    probabilities = model.predict(
        image,
        verbose=0
    )[0]

    # Verify model output
    if (
        probabilities.shape != (len(CLASS_NAMES),)
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.isclose(
            probabilities.sum(), 1.0, atol=1e-5
        )
    ):
        raise RuntimeError(
            "Invalid model output."
        )

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(
        probabilities[predicted_index]
    )

    return {
        "status": "success",
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": {
            name: float(probabilities[i])
            for i, name in enumerate(CLASS_NAMES)
        },
        "model": MODEL_NAME,
        "disclaimer": DISCLAIMER
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Oral image classification V3"
    )

    parser.add_argument(
        "image_path",
        help="Path to the oral image"
    )

    args = parser.parse_args()

    try:

        result = predict_image(args.image_path)

        print(json.dumps(result, indent=4))

    except Exception:

        print(json.dumps({
            "status": "error",
            "message": "Image prediction failed."
        }, indent=4))

        raise SystemExit(1)
