
# Basic Neural Network From Scratch

## Project Overview

This project implements a basic Artificial Neural Network (ANN) from scratch using Python and NumPy.

The model is trained to recognize handwritten digits from 0 to 9 using the MNIST dataset.

The neural network is implemented without using machine learning frameworks such as TensorFlow or PyTorch.

## Project Objectives

- Build a neural network from scratch.
- Understand forward propagation.
- Implement ReLU and Softmax activation functions.
- Calculate cross-entropy loss.
- Implement backpropagation.
- Train the model using gradient descent.
- Evaluate model performance.
- Visualize training results and predictions.

## Technologies Used

- Python 3
- NumPy
- Matplotlib
- Gzip
- urllib

## Dataset

The project uses the MNIST handwritten digit dataset.

Dataset details:

- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Number of classes: 10 (digits 0–9)
- Input features: 784 per image

## Neural Network Architecture

The neural network contains three layers:

1. Input Layer: 784 neurons
2. Hidden Layer: 128 neurons
3. Output Layer: 10 neurons

Activation functions:

- Hidden Layer: ReLU
- Output Layer: Softmax

## Working Workflow

1. Download the MNIST dataset.
2. Load and preprocess images and labels.
3. Normalize pixel values between 0 and 1.
4. Initialize neural network weights and biases.
5. Perform forward propagation.
6. Calculate cross-entropy loss.
7. Perform backpropagation.
8. Update weights using gradient descent.
9. Evaluate the model using test data.
10. Visualize training loss, accuracy, and predictions.

## Training Configuration

- Epochs: 5
- Batch Size: 128
- Learning Rate: 0.1
- Hidden Neurons: 128

## Model Performance

Training Accuracy: 96.33%

Test Accuracy: 95.87%

Final Training Loss: 0.1474

## Output Visualizations

The project generates:

- training_loss.png
- training_accuracy.png
- prediction_results.png

These files are saved in the outputs directory.

## How to Run

Install dependencies:

```bash
pip install numpy matplotlib
```

Run the project from the parent directory:

```bash
python "03–Basic Neural Network/main.py"
```

The MNIST dataset is downloaded automatically if it is not already available.

## Project Structure

```text
03–Basic Neural Network/
│
├── dataset/
├── outputs/
│   ├── training_loss.png
│   ├── training_accuracy.png
│   └── prediction_results.png
│
├── main.py
├── neural_network.py
└── README.md
```

## Conclusion

This project demonstrates how an Artificial Neural Network works internally.

It covers forward propagation, activation functions, loss calculation, backpropagation, gradient descent, and model evaluation using NumPy.

The trained model achieved 95.87% accuracy on the MNIST test dataset.
