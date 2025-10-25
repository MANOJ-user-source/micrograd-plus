"""
Tensor Module - Core tensor operations with automatic differentiation support.

This module provides the Tensor class which wraps NumPy arrays and enables
automatic gradient computation through computational graph tracking.
"""

import numpy as np
from typing import Union, Tuple, Optional, List


class Tensor:
    """
    A multi-dimensional array with automatic differentiation capabilities.

    The Tensor class wraps NumPy arrays and builds a computational graph
    to enable automatic gradient computation (backpropagation).

    Attributes:
        data (np.ndarray): The underlying numpy array containing the data
        grad (np.ndarray): The gradient of this tensor (populated after backward())
        requires_grad (bool): Whether to track operations for gradient computation
        _backward (callable): Function to compute gradients for this tensor
        _prev (set): Set of parent tensors in the computational graph
        _op (str): Operation that created this tensor (for debugging)

    Example:
        >>> x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        >>> y = x * 2
        >>> z = y.sum()
        >>> z.backward()
        >>> print(x.grad)  # Will show gradients
    """

    def __init__(self, data, requires_grad: bool = False, _children: Tuple = (), _op: str = ''):
        """
        Initialize a Tensor.

        Args:
            data: Input data (list, numpy array, or scalar)
            requires_grad: If True, track operations for gradient computation
            _children: Parent tensors (used internally)
            _op: Operation name (used internally for debugging)
        """
        # Convert input to numpy array
        if isinstance(data, Tensor):
            self.data = data.data.astype(np.float32)
        elif isinstance(data, np.ndarray):
            self.data = data.astype(np.float32)
        else:
            self.data = np.array(data, dtype=np.float32)

        self.grad = None
        self.requires_grad = requires_grad

        # Autograd variables
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    @property
    def shape(self) -> Tuple[int, ...]:
        """Return the shape of the tensor."""
        return self.data.shape

    @property
    def ndim(self) -> int:
        """Return the number of dimensions."""
        return self.data.ndim

    @property
    def size(self) -> int:
        """Return the total number of elements."""
        return self.data.size

    def __repr__(self) -> str:
        """String representation of the tensor."""
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"

    def __str__(self) -> str:
        """User-friendly string representation."""
        return f"Tensor({self.data})"

    # ==================== Arithmetic Operations ====================

    def __add__(self, other):
        """Element-wise addition: self + other"""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, requires_grad=self.requires_grad or other.requires_grad,
                     _children=(self, other), _op='+')

        def _backward():
            if self.requires_grad:
                # Handle broadcasting: sum out added dimensions
                grad = out.grad
                ndims_added = grad.ndim - self.data.ndim
                for i in range(ndims_added):
                    grad = grad.sum(axis=0)
                # Sum across dimensions where self was broadcasted
                for i, (dim, size) in enumerate(zip(grad.shape, self.data.shape)):
                    if size == 1:
                        grad = grad.sum(axis=i, keepdims=True)

                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad = self.grad + grad

            if other.requires_grad:
                grad = out.grad
                ndims_added = grad.ndim - other.data.ndim
                for i in range(ndims_added):
                    grad = grad.sum(axis=0)
                for i, (dim, size) in enumerate(zip(grad.shape, other.data.shape)):
                    if size == 1:
                        grad = grad.sum(axis=i, keepdims=True)

                if other.grad is None:
                    other.grad = grad
                else:
                    other.grad = other.grad + grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        """Element-wise multiplication: self * other"""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, requires_grad=self.requires_grad or other.requires_grad,
                     _children=(self, other), _op='*')

        def _backward():
            if self.requires_grad:
                grad = out.grad * other.data
                # Handle broadcasting
                ndims_added = grad.ndim - self.data.ndim
                for i in range(ndims_added):
                    grad = grad.sum(axis=0)
                for i, (dim, size) in enumerate(zip(grad.shape, self.data.shape)):
                    if size == 1:
                        grad = grad.sum(axis=i, keepdims=True)

                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad = self.grad + grad

            if other.requires_grad:
                grad = out.grad * self.data
                ndims_added = grad.ndim - other.data.ndim
                for i in range(ndims_added):
                    grad = grad.sum(axis=0)
                for i, (dim, size) in enumerate(zip(grad.shape, other.data.shape)):
                    if size == 1:
                        grad = grad.sum(axis=i, keepdims=True)

                if other.grad is None:
                    other.grad = grad
                else:
                    other.grad = other.grad + grad

        out._backward = _backward
        return out

    def __pow__(self, power):
        """Element-wise power: self ** power"""
        assert isinstance(power, (int, float)), "Only supporting int/float powers for now"
        out = Tensor(self.data ** power, requires_grad=self.requires_grad,
                     _children=(self,), _op=f'**{power}')

        def _backward():
            if self.requires_grad:
                grad = out.grad * (power * self.data ** (power - 1))
                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad = self.grad + grad

        out._backward = _backward
        return out

    def __neg__(self):
        """Negation: -self"""
        return self * -1

    def __sub__(self, other):
        """Subtraction: self - other"""
        return self + (-other)

    def __truediv__(self, other):
        """Division: self / other"""
        return self * (other ** -1)

    def __radd__(self, other):
        """Reverse addition: other + self"""
        return self + other

    def __rsub__(self, other):
        """Reverse subtraction: other - self"""
        return other + (-self)

    def __rmul__(self, other):
        """Reverse multiplication: other * self"""
        return self * other

    def __rtruediv__(self, other):
        """Reverse division: other / self"""
        return other * (self ** -1)

    # ==================== Matrix Operations ====================

    def matmul(self, other):
        """
        Matrix multiplication.

        Args:
            other (Tensor): Tensor to multiply with

        Returns:
            Tensor: Result of matrix multiplication
        """
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(np.matmul(self.data, other.data),
                     requires_grad=self.requires_grad or other.requires_grad,
                     _children=(self, other), _op='@')

        def _backward():
            if self.requires_grad:
                grad = np.matmul(out.grad, other.data.T)
                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad = self.grad + grad

            if other.requires_grad:
                grad = np.matmul(self.data.T, out.grad)
                if other.grad is None:
                    other.grad = grad
                else:
                    other.grad = other.grad + grad

        out._backward = _backward
        return out

    def __matmul__(self, other):
        """Matrix multiplication operator: self @ other"""
        return self.matmul(other)

    # ==================== Shape Operations ====================

    def reshape(self, *shape):
        """
        Reshape tensor to new shape.

        Args:
            *shape: New shape dimensions

        Returns:
            Tensor: Reshaped tensor
        """
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]

        out = Tensor(self.data.reshape(shape), requires_grad=self.requires_grad,
                     _children=(self,), _op='reshape')

        def _backward():
            if self.requires_grad:
                grad = out.grad.reshape(self.data.shape)
                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad = self.grad + grad

        out._backward = _backward
        return out

    def transpose(self, *axes):
        """
        Transpose tensor dimensions.

        Args:
            *axes: Permutation of dimensions

        Returns:
            Tensor: Transposed tensor
        """
        if len(axes) == 0:
            axes = None
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = axes[0]

        out = Tensor(np.transpose(self.data, axes), requires_grad=self.requires_grad,
                     _children=(self,), _op='transpose')

        def _backward():
            if self.requires_grad:
                if axes is None:
                    grad = np.transpose(out.grad)
                else:
                    # Compute inverse permutation
                    inverse_axes = np.argsort(axes)
                    grad = np.transpose(out.grad, inverse_axes)

                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad = self.grad + grad

        out._backward = _backward
        return out

    @property
    def T(self):
        """Transpose property (for 2D matrices)."""
        return self.transpose()

    # ==================== Reduction Operations ====================

    def sum(self, axis=None, keepdims=False):
        """
        Sum of tensor elements.

        Args:
            axis: Axis or axes along which to sum
            keepdims: Whether to keep reduced dimensions

        Returns:
            Tensor: Sum result
        """
        out = Tensor(np.sum(self.data, axis=axis, keepdims=keepdims),
                     requires_grad=self.requires_grad, _children=(self,), _op='sum')

        def _backward():
            if self.requires_grad:
                grad = out.grad
                if not keepdims and axis is not None:
                    grad = np.expand_dims(grad, axis=axis)
                # Broadcast gradient to match self.data shape
                grad = np.broadcast_to(grad, self.data.shape)

                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad = self.grad + grad

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        """
        Mean of tensor elements.

        Args:
            axis: Axis or axes along which to compute mean
            keepdims: Whether to keep reduced dimensions

        Returns:
            Tensor: Mean result
        """
        out = Tensor(np.mean(self.data, axis=axis, keepdims=keepdims),
                     requires_grad=self.requires_grad, _children=(self,), _op='mean')

        def _backward():
            if self.requires_grad:
                grad = out.grad
                if not keepdims and axis is not None:
                    grad = np.expand_dims(grad, axis=axis)

                # Mean gradient is divided by number of elements
                if axis is None:
                    n = self.data.size
                else:
                    n = self.data.shape[axis] if isinstance(axis, int) else np.prod([self.data.shape[a] for a in axis])

                grad = np.broadcast_to(grad / n, self.data.shape)

                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad = self.grad + grad

        out._backward = _backward
        return out

    # ==================== Activation Functions ====================

    def relu(self):
        """ReLU activation: max(0, x)"""
        out = Tensor(np.maximum(0, self.data), requires_grad=self.requires_grad,
                     _children=(self,), _op='ReLU')

        def _backward():
            if self.requires_grad:
                grad = out.grad * (self.data > 0)
                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad = self.grad + grad

        out._backward = _backward
        return out

    def sigmoid(self):
        """Sigmoid activation: 1 / (1 + exp(-x))"""
        sig = 1 / (1 + np.exp(-self.data))
        out = Tensor(sig, requires_grad=self.requires_grad, _children=(self,), _op='sigmoid')

        def _backward():
            if self.requires_grad:
                grad = out.grad * sig * (1 - sig)
                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad = self.grad + grad

        out._backward = _backward
        return out

    def tanh(self):
        """Tanh activation"""
        t = np.tanh(self.data)
        out = Tensor(t, requires_grad=self.requires_grad, _children=(self,), _op='tanh')

        def _backward():
            if self.requires_grad:
                grad = out.grad * (1 - t ** 2)
                if self.grad is None:
                    self.grad = grad
                else:
                    self.grad = self.grad + grad

        out._backward = _backward
        return out

    # ==================== Autograd ====================

    def backward(self):
        """
        Compute gradients using backpropagation.

        This method performs reverse-mode automatic differentiation,
        computing gradients for all tensors in the computational graph
        that have requires_grad=True.
        """
        # Topological sort
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # Initialize gradient
        self.grad = np.ones_like(self.data)

        # Backpropagate
        for node in reversed(topo):
            node._backward()

    def zero_grad(self):
        """Reset gradients to None."""
        self.grad = None

    # ==================== Utility Methods ====================

    def numpy(self):
        """Return underlying numpy array."""
        return self.data

    def item(self):
        """Return Python scalar (only for single-element tensors)."""
        return self.data.item()

    def detach(self):
        """Return a new Tensor detached from the computational graph."""
        return Tensor(self.data.copy(), requires_grad=False)

    def copy(self):
        """Return a copy of this tensor."""
        return Tensor(self.data.copy(), requires_grad=self.requires_grad)


# ==================== Factory Functions ====================

def zeros(*shape, requires_grad: bool = False):
    """Create a tensor filled with zeros."""
    return Tensor(np.zeros(shape), requires_grad=requires_grad)


def ones(*shape, requires_grad: bool = False):
    """Create a tensor filled with ones."""
    return Tensor(np.ones(shape), requires_grad=requires_grad)


def randn(*shape, requires_grad: bool = False):
    """Create a tensor with random values from standard normal distribution."""
    return Tensor(np.random.randn(*shape), requires_grad=requires_grad)


def rand(*shape, requires_grad: bool = False):
    """Create a tensor with random values from uniform distribution [0, 1)."""
    return Tensor(np.random.rand(*shape), requires_grad=requires_grad)


def arange(start, stop=None, step=1, requires_grad: bool = False):
    """Create a tensor with evenly spaced values."""
    if stop is None:
        stop = start
        start = 0
    return Tensor(np.arange(start, stop, step), requires_grad=requires_grad)
