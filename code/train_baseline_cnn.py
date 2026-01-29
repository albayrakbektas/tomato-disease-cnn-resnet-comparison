from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# === Paths ===
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
FIGURES_DIR = BASE_DIR / "figures"
MODELS_DIR = BASE_DIR / "models" / "baseline_cnn"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

print("BASE_DIR :", BASE_DIR)
print("TRAIN_DIR:", TRAIN_DIR)
print("VAL_DIR  :", VAL_DIR)
print("TEST_DIR :", TEST_DIR)

# === Hyperparameters ===
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
RANDOM_SEED = 42

tf.random.set_seed(RANDOM_SEED)

# === Data generators ===
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
)

val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True,
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True,
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False,  # test'te shuffle kapalı olsun
)

num_classes = train_generator.num_classes
class_indices = train_generator.class_indices
idx_to_class = {v: k for k, v in class_indices.items()}

print("\nClasses:", class_indices)

# === Baseline CNN model ===
def build_baseline_cnn(input_shape=(224, 224, 3), num_classes=10):
    model = models.Sequential()
    model.add(layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape))
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(64, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Conv2D(128, (3, 3), activation="relu"))
    model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


model = build_baseline_cnn(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=num_classes)
model.summary()

# Model özetini dosyaya kaydet (Appendix için iyi)
with open(MODELS_DIR / "baseline_model_summary.txt", "w") as f:
    model.summary(print_fn=lambda x: f.write(x + "\n"))

# === Callbacks ===
checkpoint_path = MODELS_DIR / "baseline_best.h5"

checkpoint_cb = ModelCheckpoint(
    filepath=checkpoint_path,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1,
)

earlystop_cb = EarlyStopping(
    monitor="val_accuracy",
    patience=5,
    restore_best_weights=True,
    mode="max",
    verbose=1,
)

# === Training ===
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=[checkpoint_cb, earlystop_cb],
)

# === Accuracy/Loss grafiklerini kaydet ===
def plot_history(hist, fig_path_prefix: Path):
    acc = hist.history["accuracy"]
    val_acc = hist.history["val_accuracy"]
    loss = hist.history["loss"]
    val_loss = hist.history["val_loss"]
    epochs_range = range(1, len(acc) + 1)

    # Accuracy
    plt.figure(figsize=(6, 4))
    plt.plot(epochs_range, acc, label="Train Accuracy")
    plt.plot(epochs_range, val_acc, label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Baseline CNN - Accuracy")
    plt.tight_layout()
    acc_path = FIGURES_DIR / f"{fig_path_prefix}_acc.png"
    plt.savefig(acc_path, dpi=300)
    print("Saved accuracy figure to:", acc_path)
    plt.show()

    # Loss
    plt.figure(figsize=(6, 4))
    plt.plot(epochs_range, loss, label="Train Loss")
    plt.plot(epochs_range, val_loss, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Baseline CNN - Loss")
    plt.tight_layout()
    loss_path = FIGURES_DIR / f"{fig_path_prefix}_loss.png"
    plt.savefig(loss_path, dpi=300)
    print("Saved loss figure to:", loss_path)
    plt.show()


plot_history(history, Path("baseline_cnn"))

# === Test set değerlendirmesi ===
test_steps = len(test_generator)
test_generator.reset()
y_prob = model.predict(test_generator, steps=test_steps)
y_pred = np.argmax(y_prob, axis=1)
y_true = test_generator.classes

# Genel accuracy
test_loss, test_acc = model.evaluate(test_generator, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f}, test loss: {test_loss:.4f}")

# Classification report
target_names = [idx_to_class[i] for i in range(num_classes)]
report = classification_report(y_true, y_pred, target_names=target_names)
print("\nClassification report:\n")
print(report)

with open(MODELS_DIR / "baseline_classification_report.txt", "w") as f:
    f.write(report)

# === Confusion matrix ===
cm = confusion_matrix(y_true, y_pred)
print("\nConfusion matrix:\n", cm)

plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation="nearest")
plt.title("Baseline CNN - Confusion Matrix")
plt.colorbar()
tick_marks = np.arange(num_classes)
plt.xticks(tick_marks, target_names, rotation=45, ha="right", fontsize=8)
plt.yticks(tick_marks, target_names, fontsize=8)
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.tight_layout()

cm_path = FIGURES_DIR / "baseline_cnn_confusion_matrix.png"
plt.savefig(cm_path, dpi=300)
print("Saved confusion matrix figure to:", cm_path)
plt.show()
