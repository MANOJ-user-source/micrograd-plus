"""
Optimization Algorithms.

This module provides various optimization algorithms for training neural networks.
"""

import numpy as np
from typing import List
from .tensor import Tensor


class Optimizer:
    """
    Base class for all optimizers.

    Args:
        parameters (list): List of Tensors to optimize
        lr (float): Learning rate
    """

    def __init__(self, parameters: List[Tensor], lr: float = 0.01):
        self.parameters = list(parameters)
        self.lr = lr

    def step(self):
        """
        Perform a single optimization step.

        Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement step()")

    def zero_grad(self):
        """
        Zero out gradients for all parameters.

        Call this before backward() to prevent gradient accumulation.
        """
        for param in self.parameters:
            param.zero_grad()


class SGD(Optimizer):
    """
    Stochastic Gradient Descent optimizer.

    Implements standard SGD with optional momentum.

    Args:
        parameters (list): List of Tensors to optimize
        lr (float): Learning rate. Default: 0.01
        momentum (float): Momentum factor. Default: 0 (no momentum)
        weight_decay (float): L2 regularization factor. Default: 0

    Example:
        >>> optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9)
        >>> for epoch in range(num_epochs):
        ...     optimizer.zero_grad()
        ...     loss = criterion(model(x), y)
        ...     loss.backward()
        ...     optimizer.step()
    """

    def __init__(self, parameters: List[Tensor], lr: float = 0.01,
                 momentum: float = 0.0, weight_decay: float = 0.0):
        super().__init__(parameters, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay

        # Initialize velocity for momentum
        if self.momentum > 0:
            self.velocity = [np.zeros_like(p.data) for p in self.parameters]
        else:
            self.velocity = None

    def step(self):
        """
        Perform a single optimization step.

        Updates parameters using: p = p - lr * gradient
        With momentum: v = momentum * v - lr * gradient, p = p + v
        """
        for i, param in enumerate(self.parameters):
            if param.grad is None:
                continue

            # Add weight decay (L2 regularization)
            grad = param.grad
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * param.data

            if self.momentum > 0:
                # Update velocity
                self.velocity[i] = self.momentum * self.velocity[i] - self.lr * grad
                # Update parameter
                param.data += self.velocity[i]
            else:
                # Standard SGD
                param.data -= self.lr * grad

    def __repr__(self):
        return (f"SGD(lr={self.lr}, momentum={self.momentum}, "
                f"weight_decay={self.weight_decay})")


class Adam(Optimizer):
    """
    Adam optimizer (Adaptive Moment Estimation).

    Implements the Adam algorithm with bias correction.

    Args:
        parameters (list): List of Tensors to optimize
        lr (float): Learning rate. Default: 0.001
        betas (tuple): Coefficients for computing running averages. Default: (0.9, 0.999)
        eps (float): Small value to prevent division by zero. Default: 1e-8
        weight_decay (float): L2 regularization factor. Default: 0

    Example:
        >>> optimizer = Adam(model.parameters(), lr=0.001)
        >>> for epoch in range(num_epochs):
        ...     optimizer.zero_grad()
        ...     loss = criterion(model(x), y)
        ...     loss.backward()
        ...     optimizer.step()

    Reference:
        Kingma & Ba (2015): Adam: A Method for Stochastic Optimization
    """

    def __init__(self, parameters: List[Tensor], lr: float = 0.001,
                 betas: tuple = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0):
        super().__init__(parameters, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay

        # Initialize moment estimates
        self.m = [np.zeros_like(p.data) for p in self.parameters]  # First moment
        self.v = [np.zeros_like(p.data) for p in self.parameters]  # Second moment
        self.t = 0  # Time step

    def step(self):
        """
        Perform a single optimization step.

        Updates parameters using adaptive learning rates based on
        first and second moment estimates.
        """
        self.t += 1

        for i, param in enumerate(self.parameters):
            if param.grad is None:
                continue

            # Add weight decay
            grad = param.grad
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * param.data

            # Update biased first moment estimate
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad

            # Update biased second raw moment estimate
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grad ** 2)

            # Compute bias-corrected moment estimates
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            # Update parameters
            param.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def __repr__(self):
        return (f"Adam(lr={self.lr}, betas=({self.beta1}, {self.beta2}), "
                f"eps={self.eps}, weight_decay={self.weight_decay})")


class RMSprop(Optimizer):
    """
    RMSprop optimizer.

    Maintains a moving average of squared gradients to normalize the gradient.

    Args:
        parameters (list): List of Tensors to optimize
        lr (float): Learning rate. Default: 0.01
        alpha (float): Smoothing constant. Default: 0.99
        eps (float): Small value to prevent division by zero. Default: 1e-8
        weight_decay (float): L2 regularization factor. Default: 0

    Example:
        >>> optimizer = RMSprop(model.parameters(), lr=0.01)
        >>> for epoch in range(num_epochs):
        ...     optimizer.zero_grad()
        ...     loss = criterion(model(x), y)
        ...     loss.backward()
        ...     optimizer.step()

    Reference:
        Hinton's Coursera lecture 6e
    """

    def __init__(self, parameters: List[Tensor], lr: float = 0.01,
                 alpha: float = 0.99, eps: float = 1e-8,
                 weight_decay: float = 0.0):
        super().__init__(parameters, lr)
        self.alpha = alpha
        self.eps = eps
        self.weight_decay = weight_decay

        # Initialize moving average of squared gradients
        self.v = [np.zeros_like(p.data) for p in self.parameters]

    def step(self):
        """
        Perform a single optimization step.

        Updates parameters using RMSprop adaptive learning rates.
        """
        for i, param in enumerate(self.parameters):
            if param.grad is None:
                continue

            # Add weight decay
            grad = param.grad
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * param.data

            # Update moving average of squared gradients
            self.v[i] = self.alpha * self.v[i] + (1 - self.alpha) * (grad ** 2)

            # Update parameters
            param.data -= self.lr * grad / (np.sqrt(self.v[i]) + self.eps)

    def __repr__(self):
        return (f"RMSprop(lr={self.lr}, alpha={self.alpha}, "
                f"eps={self.eps}, weight_decay={self.weight_decay})")


class AdaGrad(Optimizer):
    """
    AdaGrad optimizer.

    Adapts the learning rate for each parameter based on historical gradients.

    Args:
        parameters (list): List of Tensors to optimize
        lr (float): Learning rate. Default: 0.01
        eps (float): Small value to prevent division by zero. Default: 1e-8
        weight_decay (float): L2 regularization factor. Default: 0

    Example:
        >>> optimizer = AdaGrad(model.parameters(), lr=0.01)
        >>> for epoch in range(num_epochs):
        ...     optimizer.zero_grad()
        ...     loss = criterion(model(x), y)
        ...     loss.backward()
        ...     optimizer.step()

    Reference:
        Duchi et al. (2011): Adaptive Subgradient Methods
    """

    def __init__(self, parameters: List[Tensor], lr: float = 0.01,
                 eps: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(parameters, lr)
        self.eps = eps
        self.weight_decay = weight_decay

        # Initialize sum of squared gradients
        self.sum_squared_grad = [np.zeros_like(p.data) for p in self.parameters]

    def step(self):
        """
        Perform a single optimization step.

        Updates parameters with individually adapted learning rates.
        """
        for i, param in enumerate(self.parameters):
            if param.grad is None:
                continue

            # Add weight decay
            grad = param.grad
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * param.data

            # Accumulate squared gradients
            self.sum_squared_grad[i] += grad ** 2

            # Update parameters
            param.data -= self.lr * grad / (np.sqrt(self.sum_squared_grad[i]) + self.eps)

    def __repr__(self):
        return f"AdaGrad(lr={self.lr}, eps={self.eps}, weight_decay={self.weight_decay})"


class LRScheduler:
    """
    Base class for learning rate schedulers.

    Args:
        optimizer (Optimizer): Optimizer to schedule
    """

    def __init__(self, optimizer: Optimizer):
        self.optimizer = optimizer
        self.base_lr = optimizer.lr

    def step(self, epoch: int = None):
        """
        Update learning rate.

        Args:
            epoch (int): Current epoch number
        """
        raise NotImplementedError("Subclasses must implement step()")


class StepLR(LRScheduler):
    """
    Decays learning rate by gamma every step_size epochs.

    Args:
        optimizer (Optimizer): Optimizer to schedule
        step_size (int): Period of learning rate decay
        gamma (float): Multiplicative factor of learning rate decay. Default: 0.1

    Example:
        >>> optimizer = Adam(model.parameters(), lr=0.1)
        >>> scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
        >>> for epoch in range(100):
        ...     train(...)
        ...     scheduler.step()
    """

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1):
        super().__init__(optimizer)
        self.step_size = step_size
        self.gamma = gamma
        self.last_epoch = 0

    def step(self, epoch: int = None):
        """Update learning rate."""
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch

        if epoch % self.step_size == 0 and epoch > 0:
            self.optimizer.lr *= self.gamma


class ExponentialLR(LRScheduler):
    """
    Decays learning rate by gamma every epoch.

    Args:
        optimizer (Optimizer): Optimizer to schedule
        gamma (float): Multiplicative factor of learning rate decay

    Example:
        >>> optimizer = Adam(model.parameters(), lr=0.1)
        >>> scheduler = ExponentialLR(optimizer, gamma=0.95)
        >>> for epoch in range(100):
        ...     train(...)
        ...     scheduler.step()
    """

    def __init__(self, optimizer: Optimizer, gamma: float):
        super().__init__(optimizer)
        self.gamma = gamma

    def step(self, epoch: int = None):
        """Update learning rate."""
        self.optimizer.lr = self.base_lr * (self.gamma ** (epoch if epoch else 1))
