# Leaf Disease Classification: SVM + HOG vs MobileNetV2
# Plain Python script: run the whole file with the Play button (top right in VS Code).
# Figures are saved as PNG files in the project folder instead of popping up.
# Install first: pip install tensorflow scikit-learn scikit-image matplotlib seaborn opencv-python pandas joblib

# ===== 1. Imports and seeds
import os, glob, time, random
import numpy as np
import pandas as pd
import cv2
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_DIR = "data"          # folder containing one subfolder per class
IMG_HOG = 128              # image size for HOG (use 64 if SVM is too slow)
IMG_CNN = (224, 224)       # image size for MobileNetV2
EPOCHS = 10
BATCH = 32

# ===== 2. Load image paths and labels
classes = sorted([d for d in os.listdir(DATA_DIR)
                  if os.path.isdir(os.path.join(DATA_DIR, d))])
print("Classes:", classes)

paths, labels = [], []
for i, c in enumerate(classes):
    for ext in ("*.jpg", "*.JPG", "*.jpeg", "*.png"):
        for p in glob.glob(os.path.join(DATA_DIR, c, ext)):
            paths.append(p)
            labels.append(i)

paths, labels = np.array(paths), np.array(labels)
print("Total images:", len(paths))

# ===== 3. Split once (70/15/15) so both models use the SAME test set
X_train, X_temp, y_train, y_temp = train_test_split(
    paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)
print("Train:", len(X_train), "Val:", len(X_val), "Test:", len(X_test))

# ===== 4. Explore the data (class counts + sample images)
counts = pd.Series(labels).map(lambda i: classes[i]).value_counts()
print(counts)

plt.figure(figsize=(10, 5))
counts.plot(kind="bar")
plt.title("Images per class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=200)
plt.close()

fig, axes = plt.subplots(len(classes), 3, figsize=(7, 2.2 * len(classes)))
for r, c in enumerate(classes):
    imgs = [p for p, l in zip(paths, labels) if l == r][:3]
    for k, p in enumerate(imgs):
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        axes[r, k].imshow(img)
        axes[r, k].axis("off")
        if k == 0:
            axes[r, k].set_title(c, fontsize=8, loc="left")
plt.tight_layout()
plt.savefig("sample_images.png", dpi=200)
plt.close()

# ===== 5. MODEL 1: SVM + HOG - feature extraction
def extract_hog(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_HOG, IMG_HOG))
    return hog(img, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2))

t0 = time.time()
Xtr_hog = np.array([extract_hog(p) for p in X_train])
Xte_hog = np.array([extract_hog(p) for p in X_test])
print("HOG feature shape:", Xtr_hog.shape)
print("Feature extraction time: %.1f s" % (time.time() - t0))

# ===== 6. SVM training + timing
t0 = time.time()
svm = SVC(kernel="rbf", C=10, gamma="scale")
svm.fit(Xtr_hog, y_train)
svm_train_time = time.time() - t0
print("SVM training time: %.1f s" % svm_train_time)

# Inference time per image (includes HOG extraction, which is part of the real pipeline)
t0 = time.time()
Xte_timed = np.array([extract_hog(p) for p in X_test])
svm_pred = svm.predict(Xte_timed)
svm_infer_ms = (time.time() - t0) / len(X_test) * 1000
print("SVM inference: %.2f ms/image" % svm_infer_ms)

joblib.dump(svm, "svm_hog.pkl")

# ===== 7. MODEL 2: MobileNetV2 - build datasets
def make_ds(p_list, l_list, shuffle=False):
    def load(p, l):
        img = tf.image.decode_image(tf.io.read_file(p), channels=3,
                                    expand_animations=False)
        img = tf.image.resize(img, IMG_CNN)
        img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
        return img, l
    ds = tf.data.Dataset.from_tensor_slices((p_list, l_list))
    if shuffle:
        ds = ds.shuffle(1000, seed=SEED)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)

train_ds = make_ds(X_train, y_train, shuffle=True)
val_ds = make_ds(X_val, y_val)
test_ds = make_ds(X_test, y_test)   # NOT shuffled, so predictions line up with y_test

# ===== 8. Build and train MobileNetV2 (frozen base)
base = tf.keras.applications.MobileNetV2(input_shape=IMG_CNN + (3,),
                                         include_top=False, weights="imagenet")
base.trainable = False

model = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(classes), activation="softmax"),
])
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

t0 = time.time()
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)
mn_train_time = time.time() - t0
print("MobileNetV2 training time: %.1f s" % mn_train_time)

model.save("mobilenet_leaf.keras")

# ===== 9. MobileNetV2 inference timing + predictions
model.predict(test_ds.take(1), verbose=0)   # warm-up so timing is fair

t0 = time.time()
probs = model.predict(test_ds, verbose=0)
mn_infer_ms = (time.time() - t0) / len(X_test) * 1000
mn_pred = probs.argmax(axis=1)
print("MobileNetV2 inference: %.2f ms/image" % mn_infer_ms)

# ===== 10. Training curves (MobileNetV2)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(history.history["accuracy"], label="train")
ax[0].plot(history.history["val_accuracy"], label="val")
ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend()
ax[1].plot(history.history["loss"], label="train")
ax[1].plot(history.history["val_loss"], label="val")
ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend()
plt.tight_layout()
plt.savefig("mobilenet_curves.png", dpi=200)
plt.close()

# ===== 11. Evaluate both models: report + confusion matrices
results = {}
for name, pred in [("SVM+HOG", svm_pred), ("MobileNetV2", mn_pred)]:
    print("=" * 60)
    print(name)
    print(classification_report(y_test, pred, target_names=classes, digits=4))

    results[name] = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision (macro)": precision_score(y_test, pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y_test, pred, average="macro", zero_division=0),
        "F1-score (macro)": f1_score(y_test, pred, average="macro", zero_division=0),
    }

    cm = confusion_matrix(y_test, pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(f"cm_{name.replace('+', '_')}.png", dpi=200)
    plt.close()

# ===== 12. Final comparison table
svm_size_mb = os.path.getsize("svm_hog.pkl") / 1e6
mn_size_mb = os.path.getsize("mobilenet_leaf.keras") / 1e6

results["SVM+HOG"]["Training time (s)"] = svm_train_time
results["MobileNetV2"]["Training time (s)"] = mn_train_time
results["SVM+HOG"]["Inference (ms/image)"] = svm_infer_ms
results["MobileNetV2"]["Inference (ms/image)"] = mn_infer_ms
results["SVM+HOG"]["Model size (MB)"] = svm_size_mb
results["MobileNetV2"]["Model size (MB)"] = mn_size_mb

table = pd.DataFrame(results).round(4)
print(table)
table.to_csv("comparison_table.csv")

# ===== 13. (Optional) Which classes get confused most?
for name, pred in [("SVM+HOG", svm_pred), ("MobileNetV2", mn_pred)]:
    cm = confusion_matrix(y_test, pred)
    np.fill_diagonal(cm, 0)
    pairs = [(classes[i], classes[j], cm[i, j])
             for i in range(len(classes)) for j in range(len(classes)) if cm[i, j] > 0]
    pairs.sort(key=lambda x: -x[2])
    print(f"\nTop confusions for {name} (true -> predicted):")
    for t, p, n in pairs[:5]:
        print(f"  {t} -> {p}: {n}")