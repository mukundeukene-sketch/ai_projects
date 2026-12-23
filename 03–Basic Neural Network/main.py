
import os
import gzip
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

from neural_network import NeuralNetwork


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz"
}

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# DOWNLOAD MNIST DATASET
# ==========================================

def download_dataset():

    for filename in FILES.values():

        file_path = os.path.join(DATASET_DIR, filename)

        if os.path.exists(file_path):
            print(f"Already downloaded: {filename}")
            continue

        url = BASE_URL + filename

        print(f"Downloading {filename}...")

        urllib.request.urlretrieve(url, file_path)

        print(f"Downloaded: {filename}")


# ==========================================
# LOAD IMAGE DATA
# ==========================================

def load_images(filename):

    file_path = os.path.join(DATASET_DIR, filename)

    with gzip.open(file_path, "rb") as file:

        data = file.read()

    images = np.frombuffer(
        data,
        dtype=np.uint8,
        offset=16
    )

    images = images.reshape(-1, 784)

    return images.astype(np.float32) / 255.0


# ==========================================
# LOAD LABEL DATA
# ==========================================

def load_labels(filename):

    file_path = os.path.join(DATASET_DIR, filename)

    with gzip.open(file_path, "rb") as file:

        labels = np.frombuffer(
            file.read(),
            dtype=np.uint8,
            offset=8
        )

    return labels.astype(np.int64)


# ==========================================
# VISUALIZE PREDICTIONS
# ==========================================

def visualize_predictions(model, X_test, y_test):

    predictions = model.predict(X_test)

    plt.figure(figsize=(12, 6))

    for i in range(10):

        plt.subplot(2, 5, i + 1)

        image = X_test[i].reshape(28, 28)

        plt.imshow(image, cmap="gray")

        plt.title(
            f"Actual: {y_test[i]}\nPredicted: {predictions[i]}"
        )

        plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "prediction_results.png")
    )

    plt.show()
    plt.close()


# ==========================================
# VISUALIZE TRAINING HISTORY
# ==========================================

def visualize_training(history):

    epochs = range(1, len(history["loss"]) + 1)

    # Training Loss Graph

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["loss"],
        marker="o",
        label="Training Loss"
    )

    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "training_loss.png")
    )

    plt.show()
    plt.close()

    # Training Accuracy Graph

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        history["accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    plt.title("Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "training_accuracy.png")
    )

    plt.show()
    plt.close()


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    print("=" * 50)
    print("BASIC NEURAL NETWORK FROM SCRATCH")
    print("=" * 50)

    # Step 1: Download dataset

    print("\nStep 1: Downloading MNIST dataset")

    download_dataset()

    # Step 2: Load dataset

    print("\nStep 2: Loading dataset")

    X_train = load_images(FILES["train_images"])
    y_train = load_labels(FILES["train_labels"])

    X_test = load_images(FILES["test_images"])
    y_test = load_labels(FILES["test_labels"])

    print("Training images:", X_train.shape)
    print("Training labels:", y_train.shape)

    print("Testing images:", X_test.shape)
    print("Testing labels:", y_test.shape)

    # Step 3: Initialize Neural Network

    print("\nStep 3: Initializing Neural Network")

    model = NeuralNetwork(
        input_size=784,
        hidden_size=128,
        output_size=10
    )

    print("Input neurons: 784")
    print("Hidden neurons: 128")
    print("Output neurons: 10")

    # Step 4: Train Neural Network

    print("\nStep 4: Training Neural Network")

    history = model.train(
        X_train,
        y_train,
        epochs=5,
        batch_size=128,
        learning_rate=0.1
    )

    # Step 5: Evaluate model

    print("\nStep 5: Evaluating model")

    test_accuracy = model.calculate_accuracy(
        X_test,
        y_test
    )

    print(
        f"Test Accuracy: {test_accuracy * 100:.2f}%"
    )

    # Step 6: Visualize results

    print("\nStep 6: Visualizing results")

    visualize_training(history)

    visualize_predictions(
        model,
        X_test,
        y_test
    )

    print("\nProject completed successfully!")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
