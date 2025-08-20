import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import os

# Load dataset
img_size = 224
batch_size = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_size, img_size),
    batch_size=batch_size
)
# Capture class names BEFORE any map/cache transformations (these strip attributes)
class_names = train_ds.class_names

val_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_size, img_size),
    batch_size=batch_size
)

# Replace simple rescaling with MobileNetV2 specific preprocessing
preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input
train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y))
val_ds = val_ds.map(lambda x, y: (preprocess_input(x), y))

# Performance optimizations
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# Data augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])

# Use MobileNetV2 (transfer learning)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(img_size, img_size, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False  # freeze base

model = tf.keras.Sequential([
    data_augmentation,
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation="sigmoid")  # binary classification
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
)

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# Evaluate basic metrics
loss, acc, auc = model.evaluate(val_ds)
print(f"Validation accuracy: {acc*100:.2f}% | AUC: {auc:.3f}")

# Detailed evaluation (classification report & confusion matrix)
y_true = []
y_prob = []
for x_batch, y_batch in val_ds:
    probs = model.predict(x_batch, verbose=0).ravel()
    y_prob.extend(probs)
    y_true.extend(y_batch.numpy())

y_pred = (np.array(y_prob) > 0.5).astype(int)
report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
cm = confusion_matrix(y_true, y_pred)
print("\nClassification Report:\n", report)
print("Confusion Matrix:\n", cm)

# Plot training curves
history_dict = history.history
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history_dict['loss'], label='train_loss')
plt.plot(history_dict['val_loss'], label='val_loss')
plt.title('Loss')
plt.legend()
plt.subplot(1,2,2)
plt.plot(history_dict['accuracy'], label='train_acc')
plt.plot(history_dict['val_accuracy'], label='val_acc')
plt.title('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig('training_curves.png')
print('Saved training_curves.png')

# Save model
model.save("plant_health_model.keras")

# Optional: instructions to fine-tune top layers
print("To fine-tune: unfreeze some top base_model layers after initial training and recompile with lower lr.")
