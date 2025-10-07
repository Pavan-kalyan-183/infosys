import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle

# Path to dataset
csv_path = os.path.join("data", "fer2013", "fer2013.csv")

# Load dataset
df = pd.read_csv(csv_path)
print("✅ Dataset loaded:", df.shape)

# Map emotion labels to human-readable classes (optional)
emotion_labels = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

# Convert pixels column to numpy arrays
def process_pixels(pixels_str):
    pixels = np.array(pixels_str.split(), dtype="float32")
    return pixels.reshape(48, 48, 1)  # grayscale 48x48

# Apply to all rows
images = np.array([process_pixels(p) for p in df["pixels"]])
images = images / 255.0  # normalize to [0,1]

labels = df["emotion"].values

print("✅ Images shape:", images.shape)
print("✅ Labels shape:", labels.shape)

# Split into train/test using the "Usage" column
train_idx = df["Usage"] == "Training"
test_idx = (df["Usage"] == "PublicTest") | (df["Usage"] == "PrivateTest")

X_train, y_train = images[train_idx], labels[train_idx]
X_test, y_test = images[test_idx], labels[test_idx]

print("📊 Train set:", X_train.shape, y_train.shape)
print("📊 Test set:", X_test.shape, y_test.shape)

# Save preprocessed data (numpy)
np.save("data/X_train.npy", X_train)
np.save("data/y_train.npy", y_train)
np.save("data/X_test.npy", X_test)
np.save("data/y_test.npy", y_test)

print("✅ Preprocessed data saved as .npy files")

# Save preprocessed data (pickle, for train_model.py)
with open("data/fer2013_preprocessed.pkl", "wb") as f:
    pickle.dump({
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "emotion_labels": emotion_labels
    }, f)

print("✅ Preprocessed data also saved as data/fer2013_preprocessed.pkl")

# Show some sample images with labels
def show_samples(X, y, n=9):
    plt.figure(figsize=(6, 6))
    for i in range(n):
        plt.subplot(3, 3, i + 1)
        plt.imshow(X[i].reshape(48, 48), cmap="gray")
        plt.title(emotion_labels[y[i]])
        plt.axis("off")
    plt.tight_layout()
    plt.show()

print("✅ Visualization of first few samples...")
show_samples(X_train, y_train)
