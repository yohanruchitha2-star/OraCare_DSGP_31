import tensorflow as tf
from tensorflow.keras import layers, models

CLASS_NAMES = ["cancer", "not_cancer", "opmd"]

IMG_SIZE = (224, 224)


def build_cnn_model():

    model = models.Sequential([

        layers.Input(shape=(224, 224, 3)),

        layers.Rescaling(1.0 / 255),

        # Convolutional block 1
        layers.Conv2D(32, (3, 3), activation="relu",
                      padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Convolutional block 2
        layers.Conv2D(64, (3, 3), activation="relu",
                      padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Convolutional block 3
        layers.Conv2D(128, (3, 3), activation="relu",
                      padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Classification layers
        layers.GlobalAveragePooling2D(),

        layers.Dense(128, activation="relu"),

        layers.Dropout(0.3),

        layers.Dense(len(CLASS_NAMES), activation="softmax")

    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = build_cnn_model()
    model.summary()
