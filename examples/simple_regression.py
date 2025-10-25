"""
Simple Linear Regression Example.

This example demonstrates how to use MicroGrad-Plus for a basic regression task.
We'll fit a linear function to noisy data.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from micrograd import Tensor
from micrograd.nn import Linear, Sequential
from micrograd.optim import SGD
from micrograd.nn.losses import MSELoss
from micrograd.utils import DataLoader, ProgressBar


def generate_data(n_samples=1000):
    """
    Generate synthetic data: y = 3x + 2 + noise

    Args:
        n_samples (int): Number of samples to generate

    Returns:
        Tuple of (X, y)
    """
    np.random.seed(42)
    X = np.random.randn(n_samples, 1).astype(np.float32)
    y = 3 * X + 2 + np.random.randn(n_samples, 1).astype(np.float32) * 0.5
    return X, y


def main():
    print("=" * 60)
    print("Simple Linear Regression with MicroGrad-Plus")
    print("=" * 60)
    print()

    # Generate data
    print("Generating synthetic data...")
    X_train, y_train = generate_data(n_samples=1000)
    X_test, y_test = generate_data(n_samples=200)
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print()

    # Create model
    print("Creating model...")
    model = Linear(1, 1)  # Simple linear layer: y = wx + b
    print(model)
    print()

    # Create optimizer and loss function
    optimizer = SGD(model.parameters(), lr=0.01)
    criterion = MSELoss()

    # Training loop
    num_epochs = 50
    batch_size = 32

    print("Starting training...")
    print()

    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loader = DataLoader(X_train, y_train, batch_size=batch_size, shuffle=True)
        epoch_loss = 0
        num_batches = 0

        for batch_X, batch_y in train_loader:
            # Forward pass
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches

        # Evaluation
        if (epoch + 1) % 10 == 0:
            model.eval()
            test_X = Tensor(X_test)
            test_y = Tensor(y_test)
            test_pred = model(test_X)
            test_loss = criterion(test_pred, test_y)

            print(f"Epoch [{epoch+1}/{num_epochs}] "
                  f"Train Loss: {avg_loss:.4f} "
                  f"Test Loss: {test_loss.item():.4f}")

    print()
    print("Training complete!")
    print()

    # Display learned parameters
    print("=" * 60)
    print("Learned Parameters:")
    print("=" * 60)
    weight = model.weight.data[0, 0]
    bias = model.bias.data[0]
    print(f"Weight (should be ~3.0): {weight:.4f}")
    print(f"Bias (should be ~2.0): {bias:.4f}")
    print()
    print("True function: y = 3x + 2")
    print(f"Learned function: y = {weight:.4f}x + {bias:.4f}")
    print()

    # Test predictions
    print("=" * 60)
    print("Sample Predictions:")
    print("=" * 60)
    test_inputs = np.array([[0.0], [1.0], [2.0], [-1.0]]).astype(np.float32)
    test_inputs_tensor = Tensor(test_inputs)
    predictions = model(test_inputs_tensor)

    for inp, pred in zip(test_inputs, predictions.data):
        true_val = 3 * inp[0] + 2
        print(f"Input: {inp[0]:.1f} | Predicted: {pred[0]:.4f} | True: {true_val:.4f}")

    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
