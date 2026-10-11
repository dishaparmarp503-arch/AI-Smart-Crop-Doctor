
import os
import random
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Dataset and model paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = Path.home() / "Downloads" / "PlantVillage" / "PlantVillage"
MODEL_PATH = BASE_DIR / "potato_disease_model.keras"

IMAGE_SIZE = (180, 180)
BATCH_SIZE = 16
EPOCHS = 10
CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]

# Check dataset folders
for class_name in CLASS_NAMES:
    folder = DATASET_DIR / class_name
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {folder}"
        )

# Collect images and labels
valid_extensions = {".jpg", ".jpeg", ".png"}
image_paths = []
labels_list = []

for label, class_name in enumerate(CLASS_NAMES):
    files = [
        p for p in (DATASET_DIR / class_name).rglob("*")
        if p.is_file() and p.suffix.lower() in valid_extensions
    ]
    if not files:
        raise RuntimeError(f"No images found in {class_name}")

    image_paths.extend(str(p) for p in files)
    labels_list.extend([label] * len(files))
    print(f"{class_name}: {len(files)} images")

# Shuffle and split into training and validation sets
combined = list(zip(image_paths, labels_list))
random.Random(42).shuffle(combined)
image_paths, labels_list = zip(*combined)

split_index = int(len(image_paths) * 0.8)
train_paths = list(image_paths[:split_index])
train_labels = list(labels_list[:split_index])
val_paths = list(image_paths[split_index:])
val_labels = list(labels_list[split_index:])

print(f"\nTraining images: {len(train_paths)}")
print(f"Validation images: {len(val_paths)}")

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32)
    return image, label

def make_dataset(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(min(len(paths), 2000), seed=42)
    ds = ds.map(load_image, num_parallel_calls=2)
    ds = ds.batch(BATCH_SIZE).prefetch(1)
    return ds

train_ds = make_dataset(train_paths, train_labels, training=True)
val_ds = make_dataset(val_paths, val_labels)

# Build a CNN classifier
model = keras.Sequential([
    layers.Input(shape=(180, 180, 3)),
    layers.Rescaling(1.0 / 255),
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),

    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(len(CLASS_NAMES), activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# Train and save the model
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )
]

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

model.save(str(MODEL_PATH))

print("\nTraining complete!")
print(f"Model saved to: {MODEL_PATH}")
print("Class order:")
for index, name in enumerate(CLASS_NAMES):
    print(index, name)
