"""
MicroGrad-Plus: A lightweight deep learning framework from scratch.

This framework implements automatic differentiation, neural network layers,
and optimization algorithms without relying on TensorFlow or PyTorch.

Main Components:
    - Tensor: Core tensor class with autograd capabilities
    - nn: Neural network layers and modules
    - optim: Optimization algorithms
    - utils: Utility functions for data loading and processing

Example:
    >>> from micrograd import Tensor
    >>> from micrograd.nn import Linear, Sequential
    >>> from micrograd.optim import Adam
    >>>
    >>> # Create a simple model
    >>> model = Sequential(
    ...     Linear(784, 128),
    ...     Linear(128, 10)
    ... )
    >>>
    >>> # Training loop
    >>> optimizer = Adam(model.parameters(), lr=0.001)
    >>> for x, y in dataloader:
    ...     optimizer.zero_grad()
    ...     loss = model(x).cross_entropy(y)
    ...     loss.backward()
    ...     optimizer.step()
"""

from .tensor import Tensor, zeros, ones, randn, rand, arange

__version__ = "0.1.0"
__author__ = "Your Name"

__all__ = [
    'Tensor',
    'zeros',
    'ones',
    'randn',
    'rand',
    'arange',
]
