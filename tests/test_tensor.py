"""
Unit tests for Tensor class.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from micrograd import Tensor


def test_tensor_creation():
    """Test tensor creation from different inputs."""
    print("Testing tensor creation...")

    # From list
    t1 = Tensor([1, 2, 3])
    assert t1.shape == (3,), f"Expected shape (3,), got {t1.shape}"

    # From numpy array
    t2 = Tensor(np.array([[1, 2], [3, 4]]))
    assert t2.shape == (2, 2), f"Expected shape (2, 2), got {t2.shape}"

    # From scalar
    t3 = Tensor(5.0)
    assert t3.shape == (), f"Expected shape (), got {t3.shape}"

    print("[PASS] Tensor creation tests passed")


def test_arithmetic_operations():
    """Test basic arithmetic operations."""
    print("Testing arithmetic operations...")

    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = Tensor([4.0, 5.0, 6.0], requires_grad=True)

    # Addition
    z = x + y
    assert np.allclose(z.data, [5.0, 7.0, 9.0]), "Addition failed"

    # Subtraction
    z = x - y
    assert np.allclose(z.data, [-3.0, -3.0, -3.0]), "Subtraction failed"

    # Multiplication
    z = x * y
    assert np.allclose(z.data, [4.0, 10.0, 18.0]), "Multiplication failed"

    # Division
    z = x / y
    assert np.allclose(z.data, [0.25, 0.4, 0.5]), "Division failed"

    # Power
    z = x ** 2
    assert np.allclose(z.data, [1.0, 4.0, 9.0]), "Power failed"

    print("[PASS] Arithmetic operation tests passed")


def test_gradient_computation():
    """Test automatic differentiation."""
    print("Testing gradient computation...")

    # Simple gradient
    x = Tensor([2.0], requires_grad=True)
    y = x ** 2
    y.backward()
    assert np.allclose(x.grad, [4.0]), f"Expected gradient 4.0, got {x.grad}"

    # Chain rule
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x * 2
    z = y.sum()
    z.backward()
    assert np.allclose(x.grad, [2.0, 2.0, 2.0]), f"Expected gradient [2, 2, 2], got {x.grad}"

    print("[PASS] Gradient computation tests passed")


def test_matmul():
    """Test matrix multiplication."""
    print("Testing matrix multiplication...")

    x = Tensor([[1, 2], [3, 4]], requires_grad=True)
    y = Tensor([[5, 6], [7, 8]], requires_grad=True)

    z = x @ y
    expected = np.array([[19, 22], [43, 50]])
    assert np.allclose(z.data, expected), f"Expected {expected}, got {z.data}"

    # Test gradient
    loss = z.sum()
    loss.backward()
    assert x.grad is not None, "Gradient not computed for x"
    assert y.grad is not None, "Gradient not computed for y"

    print("[PASS] Matrix multiplication tests passed")


def test_reshape_and_transpose():
    """Test shape operations."""
    print("Testing reshape and transpose...")

    x = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)

    # Reshape
    y = x.reshape(3, 2)
    assert y.shape == (3, 2), f"Expected shape (3, 2), got {y.shape}"

    # Transpose
    z = x.T
    assert z.shape == (3, 2), f"Expected shape (3, 2), got {z.shape}"
    assert np.allclose(z.data, [[1, 4], [2, 5], [3, 6]]), "Transpose failed"

    print("[PASS] Reshape and transpose tests passed")


def test_reduction_operations():
    """Test sum and mean."""
    print("Testing reduction operations...")

    x = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)

    # Sum
    s = x.sum()
    assert np.allclose(s.data, 21), f"Expected sum 21, got {s.data}"

    # Mean
    m = x.mean()
    assert np.allclose(m.data, 3.5), f"Expected mean 3.5, got {m.data}"

    # Test gradient
    m.backward()
    expected_grad = np.ones_like(x.data) / x.size
    assert np.allclose(x.grad, expected_grad), "Mean gradient incorrect"

    print("[PASS] Reduction operation tests passed")


def test_activation_functions():
    """Test activation functions."""
    print("Testing activation functions...")

    # ReLU
    x = Tensor([-2, -1, 0, 1, 2], requires_grad=True)
    y = x.relu()
    assert np.allclose(y.data, [0, 0, 0, 1, 2]), "ReLU failed"

    # Sigmoid
    x = Tensor([0.0], requires_grad=True)
    y = x.sigmoid()
    assert np.allclose(y.data, [0.5]), f"Sigmoid(0) should be 0.5, got {y.data}"

    # Tanh
    x = Tensor([0.0], requires_grad=True)
    y = x.tanh()
    assert np.allclose(y.data, [0.0]), f"Tanh(0) should be 0, got {y.data}"

    print("[PASS] Activation function tests passed")


def test_broadcasting():
    """Test broadcasting in operations."""
    print("Testing broadcasting...")

    x = Tensor([[1, 2], [3, 4]], requires_grad=True)
    y = Tensor([10, 20], requires_grad=True)

    z = x + y
    expected = np.array([[11, 22], [13, 24]])
    assert np.allclose(z.data, expected), f"Broadcasting addition failed"

    # Test gradient with broadcasting
    loss = z.sum()
    loss.backward()
    assert y.grad.shape == y.shape, "Broadcast gradient shape mismatch"

    print("[PASS] Broadcasting tests passed")


def run_all_tests():
    """Run all tensor tests."""
    print("=" * 60)
    print("Running Tensor Tests")
    print("=" * 60)
    print()

    test_tensor_creation()
    test_arithmetic_operations()
    test_gradient_computation()
    test_matmul()
    test_reshape_and_transpose()
    test_reduction_operations()
    test_activation_functions()
    test_broadcasting()

    print()
    print("=" * 60)
    print("All Tensor Tests Passed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
