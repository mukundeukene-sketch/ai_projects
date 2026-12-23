
import numpy as np


class NeuralNetwork:

    def __init__(self, input_size=784, hidden_size=128, output_size=10):

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Initialize weights using He initialization
        self.W1 = np.random.randn(
            input_size, hidden_size
        ) * np.sqrt(2.0 / input_size)

        self.W2 = np.random.randn(
            hidden_size, output_size
        ) * np.sqrt(2.0 / hidden_size)

        # Initialize biases
        self.b1 = np.zeros((1, hidden_size))
        self.b2 = np.zeros((1, output_size))

    # ReLU activation
    def relu(self, x):
        return np.maximum(0, x)

    # ReLU derivative
    def relu_derivative(self, x):
        return (x > 0).astype(float)

    # Softmax activation
    def softmax(self, x):

        # Numerical stability
        exp_values = np.exp(
            x - np.max(x, axis=1, keepdims=True)
        )

        return exp_values / np.sum(
            exp_values, axis=1, keepdims=True
        )

    # Forward propagation
    def forward(self, X):

        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.relu(self.z1)

        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.softmax(self.z2)

        return self.a2

    # Cross-entropy loss
    def calculate_loss(self, predictions, y):

        samples = y.shape[0]

        correct_confidences = predictions[
            np.arange(samples), y
        ]

        correct_confidences = np.clip(
            correct_confidences, 1e-12, 1.0
        )

        loss = -np.mean(np.log(correct_confidences))

        return loss

    # Backpropagation and weight updates
    def backward(self, X, y, learning_rate):

        samples = X.shape[0]

        # Output layer gradient
        dz2 = self.a2.copy()

        dz2[np.arange(samples), y] -= 1
        dz2 /= samples

        dW2 = np.dot(self.a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        # Hidden layer gradient
        dz1 = np.dot(dz2, self.W2.T)
        dz1 *= self.relu_derivative(self.z1)

        dW1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient descent
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2

        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

    # Training
    def train(self, X, y, epochs=5, batch_size=128, learning_rate=0.1):

        history = {
            "loss": [],
            "accuracy": []
        }

        total_samples = X.shape[0]

        for epoch in range(epochs):

            # Shuffle training data
            indices = np.random.permutation(total_samples)

            X_shuffled = X[indices]
            y_shuffled = y[indices]

            epoch_loss = 0
            batches = 0

            for start in range(0, total_samples, batch_size):

                end = start + batch_size

                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                # Forward pass
                predictions = self.forward(X_batch)

                # Calculate loss
                loss = self.calculate_loss(
                    predictions, y_batch
                )

                # Backward pass
                self.backward(
                    X_batch, y_batch, learning_rate
                )

                epoch_loss += loss
                batches += 1

            # Evaluate training accuracy
            predictions = self.forward(X)
            predicted_labels = np.argmax(predictions, axis=1)

            accuracy = np.mean(predicted_labels == y)

            average_loss = epoch_loss / batches

            history["loss"].append(average_loss)
            history["accuracy"].append(accuracy)

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Loss: {average_loss:.4f} | "
                f"Accuracy: {accuracy * 100:.2f}%"
            )

        return history

    # Prediction
    def predict(self, X):

        probabilities = self.forward(X)

        return np.argmax(probabilities, axis=1)

    # Accuracy calculation
    def calculate_accuracy(self, X, y):

        predictions = self.predict(X)

        return np.mean(predictions == y)
