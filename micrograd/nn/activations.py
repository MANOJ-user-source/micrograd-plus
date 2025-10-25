"""
Activation Functions.

This module provides common neural network activation functions.
"""

import numpy as np
from ..tensor import Tensor
from .module import Module


class ReLU(Module):
    """
    Rectified Linear Unit activation.

    Applies: f(x) = max(0, x)

    Example:
        >>> relu = ReLU()
        >>> x = Tensor([-1, 0, 1, 2])
        >>> output = relu(x)  # [0, 0, 1, 2]
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): Input tensor

        Returns:
            Tensor: ReLU activation applied
        """
        return x.relu()

    def __repr__(self):
        return "ReLU()"


class LeakyReLU(Module):
    """
    Leaky Rectified Linear Unit activation.

    Applies: f(x) = x if x > 0 else alpha * x

    Args:
        alpha (float): Negative slope. Default: 0.01

    Example:
        >>> lrelu = LeakyReLU(alpha=0.01)
        >>> x = Tensor([-1, 0, 1, 2])
        >>> output = lrelu(x)
    """

    def __init__(self, alpha: float = 0.01):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): Input tensor

        Returns:
            Tensor: Leaky ReLU activation applied
        """
        out_data = np.where(x.data > 0, x.data, self.alpha * x.data)
        out = Tensor(out_data, requires_grad=x.requires_grad, _children=(x,), _op='leaky_relu')

        def _backward():
            if x.requires_grad:
                grad = out.grad * np.where(x.data > 0, 1, self.alpha)
                if x.grad is None:
                    x.grad = grad
                else:
                    x.grad += grad

        out._backward = _backward
        return out

    def __repr__(self):
        return f"LeakyReLU(alpha={self.alpha})"


class Sigmoid(Module):
    """
    Sigmoid activation.

    Applies: f(x) = 1 / (1 + exp(-x))

    Example:
        >>> sigmoid = Sigmoid()
        >>> x = Tensor([0, 1, 2])
        >>> output = sigmoid(x)
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): Input tensor

        Returns:
            Tensor: Sigmoid activation applied
        """
        return x.sigmoid()

    def __repr__(self):
        return "Sigmoid()"


class Tanh(Module):
    """
    Hyperbolic tangent activation.

    Applies: f(x) = tanh(x)

    Example:
        >>> tanh = Tanh()
        >>> x = Tensor([0, 1, 2])
        >>> output = tanh(x)
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): Input tensor

        Returns:
            Tensor: Tanh activation applied
        """
        return x.tanh()

    def __repr__(self):
        return "Tanh()"


class Softmax(Module):
    """
    Softmax activation.

    Converts logits to probabilities: softmax(x_i) = exp(x_i) / sum(exp(x_j))

    Args:
        dim (int): Dimension along which to apply softmax. Default: -1

    Example:
        >>> softmax = Softmax(dim=-1)
        >>> x = Tensor([[1, 2, 3], [1, 2, 3]])
        >>> output = softmax(x)  # Each row sums to 1
    """

    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): Input tensor (logits)

        Returns:
            Tensor: Softmax probabilities
        """
        # Subtract max for numerical stability
        x_shifted = x.data - np.max(x.data, axis=self.dim, keepdims=True)
        exp_x = np.exp(x_shifted)
        softmax = exp_x / np.sum(exp_x, axis=self.dim, keepdims=True)

        out = Tensor(softmax, requires_grad=x.requires_grad, _children=(x,), _op='softmax')

        def _backward():
            if x.requires_grad:
                # Gradient of softmax: s * (1 - s) for diagonal, -s_i * s_j for off-diagonal
                # Simplified: grad_out * s - s * sum(grad_out * s)
                s = out.data
                grad_out = out.grad

                grad = grad_out * s
                sum_grad = np.sum(grad, axis=self.dim, keepdims=True)
                grad = grad - s * sum_grad

                if x.grad is None:
                    x.grad = grad
                else:
                    x.grad += grad

        out._backward = _backward
        return out

    def __repr__(self):
        return f"Softmax(dim={self.dim})"


class ELU(Module):
    """
    Exponential Linear Unit activation.

    Applies: f(x) = x if x > 0 else alpha * (exp(x) - 1)

    Args:
        alpha (float): Scale for negative values. Default: 1.0

    Example:
        >>> elu = ELU(alpha=1.0)
        >>> x = Tensor([-1, 0, 1])
        >>> output = elu(x)
    """

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): Input tensor

        Returns:
            Tensor: ELU activation applied
        """
        out_data = np.where(x.data > 0, x.data, self.alpha * (np.exp(x.data) - 1))
        out = Tensor(out_data, requires_grad=x.requires_grad, _children=(x,), _op='elu')

        def _backward():
            if x.requires_grad:
                grad = out.grad * np.where(x.data > 0, 1, out.data + self.alpha)
                if x.grad is None:
                    x.grad = grad
                else:
                    x.grad += grad

        out._backward = _backward
        return out

    def __repr__(self):
        return f"ELU(alpha={self.alpha})"
