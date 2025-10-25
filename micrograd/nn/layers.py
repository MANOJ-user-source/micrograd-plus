"""
Neural Network Layers.

This module provides common neural network layers including:
- Linear (fully connected)
- Conv2D (2D convolution)
- BatchNorm1D (batch normalization)
- Dropout (regularization)
- Flatten (reshape)
- Sequential (container)
"""

import numpy as np
from ..tensor import Tensor
from .module import Module


class Linear(Module):
    """
    Fully connected (dense) layer.

    Applies linear transformation: y = xW^T + b

    Args:
        in_features (int): Size of input features
        out_features (int): Size of output features
        bias (bool): If True, add learnable bias. Default: True

    Attributes:
        weight (Tensor): Learnable weights of shape (out_features, in_features)
        bias (Tensor): Learnable bias of shape (out_features,)

    Example:
        >>> layer = Linear(784, 128)
        >>> x = Tensor(np.random.randn(32, 784))  # batch_size=32
        >>> output = layer(x)  # shape: (32, 128)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Initialize weights using He initialization
        # Good for ReLU activations: std = sqrt(2 / n_in)
        std = np.sqrt(2.0 / in_features)
        self.weight = Tensor(
            np.random.randn(out_features, in_features).astype(np.float32) * std,
            requires_grad=True
        )
        self.register_parameter(self.weight)

        if bias:
            self.bias = Tensor(np.zeros(out_features, dtype=np.float32), requires_grad=True)
            self.register_parameter(self.bias)
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): Input tensor of shape (batch_size, in_features)

        Returns:
            Tensor: Output tensor of shape (batch_size, out_features)
        """
        # x @ W^T
        out = x @ self.weight.T

        if self.bias is not None:
            out = out + self.bias

        return out

    def __repr__(self):
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None})"


class Conv2D(Module):
    """
    2D Convolutional layer.

    Applies 2D convolution over input tensor.

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int or tuple): Size of convolving kernel
        stride (int): Stride of convolution. Default: 1
        padding (int): Padding added to input. Default: 0
        bias (bool): If True, add learnable bias. Default: True

    Example:
        >>> conv = Conv2D(3, 64, kernel_size=3, padding=1)
        >>> x = Tensor(np.random.randn(32, 3, 28, 28))  # (batch, channels, height, width)
        >>> output = conv(x)  # shape: (32, 64, 28, 28)
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding

        # Initialize weights
        k = np.sqrt(1.0 / (in_channels * self.kernel_size[0] * self.kernel_size[1]))
        self.weight = Tensor(
            np.random.uniform(-k, k, (out_channels, in_channels, *self.kernel_size)).astype(np.float32),
            requires_grad=True
        )
        self.register_parameter(self.weight)

        if bias:
            self.bias = Tensor(np.random.uniform(-k, k, out_channels).astype(np.float32), requires_grad=True)
            self.register_parameter(self.bias)
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass using im2col for efficiency.

        Args:
            x (Tensor): Input tensor of shape (batch, in_channels, height, width)

        Returns:
            Tensor: Output tensor of shape (batch, out_channels, out_height, out_width)
        """
        batch_size, in_channels, in_h, in_w = x.shape

        # Add padding
        if self.padding > 0:
            x_padded = np.pad(x.data, ((0, 0), (0, 0), (self.padding, self.padding),
                                       (self.padding, self.padding)), mode='constant')
        else:
            x_padded = x.data

        # Calculate output dimensions
        out_h = (in_h + 2 * self.padding - self.kernel_size[0]) // self.stride + 1
        out_w = (in_w + 2 * self.padding - self.kernel_size[1]) // self.stride + 1

        # im2col transformation
        col = self._im2col(x_padded, self.kernel_size, self.stride, out_h, out_w)

        # Reshape weights: (out_channels, in_channels * kH * kW)
        weight_col = self.weight.data.reshape(self.out_channels, -1)

        # Matrix multiplication
        out = np.dot(weight_col, col)

        # Add bias
        if self.bias is not None:
            out += self.bias.data.reshape(-1, 1)

        # Reshape to (batch, out_channels, out_h, out_w)
        out = out.reshape(self.out_channels, batch_size, out_h, out_w)
        out = out.transpose(1, 0, 2, 3)

        # Wrap in Tensor for autograd
        result = Tensor(out, requires_grad=x.requires_grad or self.weight.requires_grad,
                       _children=(x, self.weight), _op='conv2d')

        # Store values for backward pass
        result._conv_cache = (x_padded, col, weight_col, out_h, out_w)

        def _backward():
            if x.requires_grad or self.weight.requires_grad:
                grad_out = result.grad
                x_padded, col, weight_col, out_h, out_w = result._conv_cache

                # Reshape grad_out
                grad_out_reshaped = grad_out.transpose(1, 0, 2, 3).reshape(self.out_channels, -1)

                if self.weight.requires_grad:
                    # Gradient for weights
                    grad_weight = np.dot(grad_out_reshaped, col.T)
                    grad_weight = grad_weight.reshape(self.weight.shape)
                    if self.weight.grad is None:
                        self.weight.grad = grad_weight
                    else:
                        self.weight.grad += grad_weight

                if self.bias is not None and self.bias.requires_grad:
                    # Gradient for bias
                    grad_bias = np.sum(grad_out_reshaped, axis=1)
                    if self.bias.grad is None:
                        self.bias.grad = grad_bias
                    else:
                        self.bias.grad += grad_bias

                if x.requires_grad:
                    # Gradient for input
                    grad_col = np.dot(weight_col.T, grad_out_reshaped)
                    grad_x = self._col2im(grad_col, x_padded.shape, self.kernel_size,
                                         self.stride, out_h, out_w)

                    # Remove padding
                    if self.padding > 0:
                        grad_x = grad_x[:, :, self.padding:-self.padding, self.padding:-self.padding]

                    if x.grad is None:
                        x.grad = grad_x
                    else:
                        x.grad += grad_x

        result._backward = _backward
        return result

    def _im2col(self, x, kernel_size, stride, out_h, out_w):
        """Convert image to column matrix for efficient convolution."""
        batch_size, channels, height, width = x.shape
        kh, kw = kernel_size

        col = np.zeros((batch_size, channels, kh, kw, out_h, out_w), dtype=x.dtype)

        for y in range(kh):
            y_max = y + stride * out_h
            for x_idx in range(kw):
                x_max = x_idx + stride * out_w
                col[:, :, y, x_idx, :, :] = x[:, :, y:y_max:stride, x_idx:x_max:stride]

        col = col.transpose(0, 4, 5, 1, 2, 3).reshape(batch_size * out_h * out_w, -1)
        return col.T

    def _col2im(self, col, x_shape, kernel_size, stride, out_h, out_w):
        """Convert column matrix back to image."""
        batch_size, channels, height, width = x_shape
        kh, kw = kernel_size

        col = col.T.reshape(batch_size, out_h, out_w, channels, kh, kw)
        col = col.transpose(0, 3, 4, 5, 1, 2)

        img = np.zeros(x_shape, dtype=col.dtype)
        for y in range(kh):
            y_max = y + stride * out_h
            for x_idx in range(kw):
                x_max = x_idx + stride * out_w
                img[:, :, y:y_max:stride, x_idx:x_max:stride] += col[:, :, y, x_idx, :, :]

        return img

    def __repr__(self):
        return (f"Conv2D(in_channels={self.in_channels}, out_channels={self.out_channels}, "
                f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding})")


class BatchNorm1D(Module):
    """
    Batch Normalization for 1D data.

    Normalizes inputs across the batch dimension.

    Args:
        num_features (int): Number of features (channels)
        eps (float): Small value to avoid division by zero. Default: 1e-5
        momentum (float): Momentum for running statistics. Default: 0.1

    Example:
        >>> bn = BatchNorm1D(128)
        >>> x = Tensor(np.random.randn(32, 128))
        >>> output = bn(x)
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        # Learnable parameters
        self.gamma = Tensor(np.ones(num_features, dtype=np.float32), requires_grad=True)
        self.beta = Tensor(np.zeros(num_features, dtype=np.float32), requires_grad=True)
        self.register_parameter(self.gamma)
        self.register_parameter(self.beta)

        # Running statistics (not learnable)
        self.running_mean = np.zeros(num_features, dtype=np.float32)
        self.running_var = np.ones(num_features, dtype=np.float32)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): Input tensor of shape (batch_size, num_features)

        Returns:
            Tensor: Normalized output
        """
        if self.training:
            # Calculate batch statistics
            mean = np.mean(x.data, axis=0)
            var = np.var(x.data, axis=0)

            # Update running statistics
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
        else:
            # Use running statistics during evaluation
            mean = self.running_mean
            var = self.running_var

        # Normalize
        x_norm = (x.data - mean) / np.sqrt(var + self.eps)

        # Scale and shift
        out = Tensor(x_norm, requires_grad=x.requires_grad, _children=(x,), _op='batchnorm')
        out = out * self.gamma + self.beta

        return out

    def __repr__(self):
        return f"BatchNorm1D(num_features={self.num_features}, eps={self.eps}, momentum={self.momentum})"


class Dropout(Module):
    """
    Dropout layer for regularization.

    Randomly zeros elements with probability p during training.

    Args:
        p (float): Probability of dropping a neuron. Default: 0.5

    Example:
        >>> dropout = Dropout(p=0.5)
        >>> x = Tensor(np.random.randn(32, 128))
        >>> output = dropout(x)
    """

    def __init__(self, p: float = 0.5):
        super().__init__()
        assert 0 <= p < 1, "Dropout probability must be in [0, 1)"
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): Input tensor

        Returns:
            Tensor: Output with dropout applied (if training)
        """
        if not self.training or self.p == 0:
            return x

        # Create dropout mask
        mask = np.random.binomial(1, 1 - self.p, size=x.shape)
        # Scale by 1/(1-p) to maintain expected value
        out_data = x.data * mask / (1 - self.p)

        out = Tensor(out_data, requires_grad=x.requires_grad, _children=(x,), _op='dropout')

        def _backward():
            if x.requires_grad:
                grad = out.grad * mask / (1 - self.p)
                if x.grad is None:
                    x.grad = grad
                else:
                    x.grad += grad

        out._backward = _backward
        return out

    def __repr__(self):
        return f"Dropout(p={self.p})"


class Flatten(Module):
    """
    Flatten layer to reshape multi-dimensional input to 2D.

    Args:
        start_dim (int): First dimension to flatten. Default: 1 (preserve batch)

    Example:
        >>> flatten = Flatten()
        >>> x = Tensor(np.random.randn(32, 3, 28, 28))
        >>> output = flatten(x)  # shape: (32, 2352)
    """

    def __init__(self, start_dim: int = 1):
        super().__init__()
        self.start_dim = start_dim

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): Input tensor

        Returns:
            Tensor: Flattened tensor
        """
        batch_size = x.shape[0]
        return x.reshape(batch_size, -1)

    def __repr__(self):
        return f"Flatten(start_dim={self.start_dim})"


class Sequential(Module):
    """
    Sequential container for layers.

    Passes input through layers in sequence.

    Args:
        *layers: Variable number of layer modules

    Example:
        >>> model = Sequential(
        ...     Linear(784, 256),
        ...     ReLU(),
        ...     Dropout(0.5),
        ...     Linear(256, 10)
        ... )
        >>> output = model(input)
    """

    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)
        for layer in self.layers:
            if isinstance(layer, Module):
                self.register_module(layer)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through all layers.

        Args:
            x (Tensor): Input tensor

        Returns:
            Tensor: Output after passing through all layers
        """
        for layer in self.layers:
            x = layer(x)
        return x

    def __repr__(self):
        layer_str = "\n  ".join([f"({i}): {layer}" for i, layer in enumerate(self.layers)])
        return f"Sequential(\n  {layer_str}\n)"

    def __getitem__(self, idx):
        """Access layer by index."""
        return self.layers[idx]

    def __len__(self):
        """Return number of layers."""
        return len(self.layers)
