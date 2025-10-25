"""
Unit tests for neural network layers.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from micrograd import Tensor
from micrograd.nn import Linear, ReLU, Sigmoid, Dropout, Sequential
from micrograd.nn.losses import MSELoss, CrossEntropyLoss, BCELoss


def test_linear_layer():
    """Test Linear layer."""
    print("Testing Linear layer...")

    layer = Linear(10, 5)

    # Test forward pass
    x = Tensor(np.random.randn(3, 10))
    output = layer(x)

    assert output.shape == (3, 5), f"Expected shape (3, 5), got {output.shape}"
    assert output.requires_grad, "Output should require grad"

    # Test gradient
    loss = output.sum()
    loss.backward()

    assert layer.weight.grad is not None, "Weight gradient not computed"
    assert layer.bias.grad is not None, "Bias gradient not computed"

    print("✓ Linear layer tests passed")


def test_activation_layers():
    """Test activation layers."""
    print("Testing activation layers...")

    x = Tensor([-2, -1, 0, 1, 2], requires_grad=True)

    # ReLU
    relu = ReLU()
    output = relu(x)
    assert np.allclose(output.data, [0, 0, 0, 1, 2]), "ReLU failed"

    # Sigmoid
    sigmoid = Sigmoid()
    output = sigmoid(Tensor([0.0]))
    assert np.allclose(output.data, [0.5]), "Sigmoid failed"

    print("✓ Activation layer tests passed")


def test_dropout_layer():
    """Test Dropout layer."""
    print("Testing Dropout layer...")

    dropout = Dropout(p=0.5)
    x = Tensor(np.ones((100, 10)), requires_grad=True)

    # Training mode
    dropout.train()
    output = dropout(x)

    # Some values should be zero
    assert np.any(output.data == 0), "Dropout should zero out some values in training"

    # Evaluation mode
    dropout.eval()
    output = dropout(x)

    # All values should be preserved
    assert np.allclose(output.data, x.data), "Dropout should preserve values in eval mode"

    print("✓ Dropout layer tests passed")


def test_sequential():
    """Test Sequential container."""
    print("Testing Sequential...")

    model = Sequential(
        Linear(10, 20),
        ReLU(),
        Linear(20, 5)
    )

    x = Tensor(np.random.randn(3, 10))
    output = model(x)

    assert output.shape == (3, 5), f"Expected shape (3, 5), got {output.shape}"

    # Test parameters
    params = model.parameters()
    assert len(params) > 0, "Sequential should have parameters"

    print("✓ Sequential tests passed")


def test_mse_loss():
    """Test MSE loss."""
    print("Testing MSE loss...")

    criterion = MSELoss()

    pred = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    target = Tensor([[1.0, 2.0], [3.0, 4.0]])

    loss = criterion(pred, target)
    assert np.allclose(loss.data, 0.0), "MSE should be 0 for identical inputs"

    # Test gradient
    loss.backward()
    assert pred.grad is not None, "Gradient should be computed"

    print("✓ MSE loss tests passed")


def test_cross_entropy_loss():
    """Test Cross Entropy loss."""
    print("Testing Cross Entropy loss...")

    criterion = CrossEntropyLoss()

    # Logits
    logits = Tensor([[2.0, 1.0, 0.1], [0.1, 2.0, 1.0]], requires_grad=True)
    targets = Tensor([0, 1])  # Class indices

    loss = criterion(logits, targets)

    assert loss.data > 0, "Loss should be positive"
    assert np.isfinite(loss.data), "Loss should be finite"

    # Test gradient
    loss.backward()
    assert logits.grad is not None, "Gradient should be computed"
    assert logits.grad.shape == logits.shape, "Gradient shape mismatch"

    print("✓ Cross Entropy loss tests passed")


def test_bce_loss():
    """Test Binary Cross Entropy loss."""
    print("Testing BCE loss...")

    criterion = BCELoss()

    # Probabilities
    pred = Tensor([[0.8], [0.3], [0.6]], requires_grad=True)
    target = Tensor([[1.0], [0.0], [1.0]])

    loss = criterion(pred, target)

    assert loss.data > 0, "Loss should be positive"
    assert np.isfinite(loss.data), "Loss should be finite"

    # Test gradient
    loss.backward()
    assert pred.grad is not None, "Gradient should be computed"

    print("✓ BCE loss tests passed")


def test_simple_training():
    """Test a simple training loop."""
    print("Testing simple training loop...")

    from micrograd.optim import SGD

    # Create simple model
    model = Sequential(
        Linear(2, 4),
        ReLU(),
        Linear(4, 1)
    )

    # Simple data: y = 2*x1 + 3*x2
    X = np.array([[1, 1], [2, 2], [3, 3], [4, 4]], dtype=np.float32)
    y = np.array([[5], [10], [15], [20]], dtype=np.float32)

    optimizer = SGD(model.parameters(), lr=0.01)
    criterion = MSELoss()

    initial_loss = None

    # Train for a few epochs
    for epoch in range(100):
        X_tensor = Tensor(X, requires_grad=False)
        y_tensor = Tensor(y, requires_grad=False)

        # Forward
        pred = model(X_tensor)
        loss = criterion(pred, y_tensor)

        if initial_loss is None:
            initial_loss = loss.item()

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    final_loss = loss.item()

    # Loss should decrease
    assert final_loss < initial_loss, f"Loss should decrease: {initial_loss} -> {final_loss}"

    print(f"✓ Training test passed (loss: {initial_loss:.4f} -> {final_loss:.4f})")


def run_all_tests():
    """Run all neural network tests."""
    print("=" * 60)
    print("Running Neural Network Tests")
    print("=" * 60)
    print()

    test_linear_layer()
    test_activation_layers()
    test_dropout_layer()
    test_sequential()
    test_mse_loss()
    test_cross_entropy_loss()
    test_bce_loss()
    test_simple_training()

    print()
    print("=" * 60)
    print("All Neural Network Tests Passed! ✓")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
