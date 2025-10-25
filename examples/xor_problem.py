"""
XOR Problem - Classic Neural Network Example.

Demonstrates learning the XOR function, which is not linearly separable.
This shows that our network can learn non-linear decision boundaries.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from micrograd import Tensor
from micrograd.nn import Linear, Sequential, ReLU, Sigmoid
from micrograd.optim import Adam
from micrograd.nn.losses import BCEWithLogitsLoss


def create_xor_data():
    """
    Create XOR dataset.

    Returns:
        Tuple of (X, y)
    """
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=np.float32)

    y = np.array([[0], [1], [1], [0]], dtype=np.float32)

    return X, y


class XORNetwork:
    """
    Simple neural network for XOR problem.

    Architecture: 2 -> 4 -> 1
    """

    def __init__(self):
        self.fc1 = Linear(2, 4)
        self.relu = ReLU()
        self.fc2 = Linear(4, 1)

    def __call__(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

    def parameters(self):
        params = []
        params.extend(self.fc1.parameters())
        params.extend(self.fc2.parameters())
        return params


def main():
    print("=" * 60)
    print("XOR Problem with MicroGrad-Plus")
    print("=" * 60)
    print()

    # Create data
    X, y = create_xor_data()
    print("XOR Truth Table:")
    print("-" * 30)
    for inputs, output in zip(X, y):
        print(f"{int(inputs[0])} XOR {int(inputs[1])} = {int(output[0])}")
    print()

    # Create model
    model = XORNetwork()
    optimizer = Adam(model.parameters(), lr=0.01)
    criterion = BCEWithLogitsLoss()

    # Training
    num_epochs = 5000
    print(f"Training for {num_epochs} epochs...")
    print()

    for epoch in range(num_epochs):
        # Forward pass
        X_tensor = Tensor(X)
        y_tensor = Tensor(y)

        logits = model(X_tensor)
        loss = criterion(logits, y_tensor)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Print progress
        if (epoch + 1) % 500 == 0:
            print(f"Epoch [{epoch+1:5d}/{num_epochs}] Loss: {loss.item():.6f}")

    print()
    print("=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print()

    # Test predictions
    print("Predictions:")
    print("-" * 30)

    X_tensor = Tensor(X)
    logits = model(X_tensor)

    # Apply sigmoid to get probabilities
    probs = 1 / (1 + np.exp(-logits.data))

    for inputs, true_output, prob in zip(X, y, probs):
        predicted = 1 if prob[0] > 0.5 else 0
        status = "[CORRECT]" if predicted == true_output[0] else "[WRONG]"
        print(f"{int(inputs[0])} XOR {int(inputs[1])} = "
              f"{predicted} (prob={prob[0]:.4f}, true={int(true_output[0])}) {status}")

    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
