"""
Loss Functions.

This module provides common loss functions for training neural networks.
"""

import numpy as np
from ..tensor import Tensor
from .module import Module


class MSELoss(Module):
    """
    Mean Squared Error Loss.

    Computes: L = mean((predicted - target)^2)

    Args:
        reduction (str): Reduction method: 'mean', 'sum', or 'none'. Default: 'mean'

    Example:
        >>> criterion = MSELoss()
        >>> predicted = Tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> target = Tensor([[1.5, 2.5], [3.5, 4.5]])
        >>> loss = criterion(predicted, target)
    """

    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        assert reduction in ['mean', 'sum', 'none'], "Reduction must be 'mean', 'sum', or 'none'"
        self.reduction = reduction

    def forward(self, predicted: Tensor, target: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            predicted (Tensor): Model predictions
            target (Tensor): Ground truth values

        Returns:
            Tensor: Loss value
        """
        # Convert target to Tensor if needed
        if not isinstance(target, Tensor):
            target = Tensor(target)

        # Compute squared error
        diff = predicted - target
        squared_error = diff ** 2

        if self.reduction == 'mean':
            return squared_error.mean()
        elif self.reduction == 'sum':
            return squared_error.sum()
        else:
            return squared_error

    def __repr__(self):
        return f"MSELoss(reduction='{self.reduction}')"


class CrossEntropyLoss(Module):
    """
    Cross Entropy Loss for classification.

    Combines LogSoftmax and NLLLoss in one operation.
    Expects raw logits as input (not probabilities).

    Args:
        reduction (str): Reduction method: 'mean', 'sum', or 'none'. Default: 'mean'

    Example:
        >>> criterion = CrossEntropyLoss()
        >>> logits = Tensor([[2.0, 1.0, 0.1], [0.1, 2.0, 1.0]])  # Raw scores
        >>> targets = Tensor([0, 1])  # Class indices
        >>> loss = criterion(logits, targets)
    """

    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        assert reduction in ['mean', 'sum', 'none'], "Reduction must be 'mean', 'sum', or 'none'"
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            logits (Tensor): Raw model outputs of shape (batch_size, num_classes)
            targets (Tensor): Class indices of shape (batch_size,)

        Returns:
            Tensor: Loss value
        """
        # Convert targets to numpy if needed
        if isinstance(targets, Tensor):
            targets_np = targets.data.astype(np.int32)
        else:
            targets_np = np.array(targets, dtype=np.int32)

        batch_size = logits.shape[0]
        num_classes = logits.shape[1]

        # Numerical stability: subtract max
        logits_shifted = logits.data - np.max(logits.data, axis=1, keepdims=True)

        # Compute log softmax
        exp_logits = np.exp(logits_shifted)
        log_softmax = logits_shifted - np.log(np.sum(exp_logits, axis=1, keepdims=True))

        # Negative log likelihood
        nll = -log_softmax[np.arange(batch_size), targets_np]

        # Apply reduction
        if self.reduction == 'mean':
            loss_value = np.mean(nll)
        elif self.reduction == 'sum':
            loss_value = np.sum(nll)
        else:
            loss_value = nll

        # Create output tensor
        out = Tensor(loss_value, requires_grad=logits.requires_grad, _children=(logits,), _op='cross_entropy')

        def _backward():
            if logits.requires_grad:
                # Gradient of cross entropy: softmax(logits) - one_hot(targets)
                softmax = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

                # Create one-hot encoded targets
                one_hot = np.zeros_like(softmax)
                one_hot[np.arange(batch_size), targets_np] = 1

                grad = softmax - one_hot

                # Apply reduction gradient
                if self.reduction == 'mean':
                    grad = grad / batch_size
                elif self.reduction == 'none':
                    # Expand gradient for each sample
                    grad = grad * out.grad.reshape(-1, 1)

                if logits.grad is None:
                    logits.grad = grad
                else:
                    logits.grad += grad

        out._backward = _backward
        return out

    def __repr__(self):
        return f"CrossEntropyLoss(reduction='{self.reduction}')"


class BCELoss(Module):
    """
    Binary Cross Entropy Loss.

    Computes: L = -[y*log(p) + (1-y)*log(1-p)]

    Args:
        reduction (str): Reduction method: 'mean', 'sum', or 'none'. Default: 'mean'

    Example:
        >>> criterion = BCELoss()
        >>> predicted = Tensor([[0.8], [0.3], [0.6]])  # Probabilities
        >>> target = Tensor([[1.0], [0.0], [1.0]])
        >>> loss = criterion(predicted, target)
    """

    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        assert reduction in ['mean', 'sum', 'none'], "Reduction must be 'mean', 'sum', or 'none'"
        self.reduction = reduction

    def forward(self, predicted: Tensor, target: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            predicted (Tensor): Predicted probabilities (must be in [0, 1])
            target (Tensor): Ground truth binary labels

        Returns:
            Tensor: Loss value
        """
        # Convert target to Tensor if needed
        if not isinstance(target, Tensor):
            target = Tensor(target)

        # Clip predictions for numerical stability
        eps = 1e-7
        p = np.clip(predicted.data, eps, 1 - eps)

        # Compute binary cross entropy
        bce = -(target.data * np.log(p) + (1 - target.data) * np.log(1 - p))

        # Apply reduction
        if self.reduction == 'mean':
            loss_value = np.mean(bce)
        elif self.reduction == 'sum':
            loss_value = np.sum(bce)
        else:
            loss_value = bce

        out = Tensor(loss_value, requires_grad=predicted.requires_grad,
                    _children=(predicted,), _op='bce')

        def _backward():
            if predicted.requires_grad:
                # Gradient: -(y/p - (1-y)/(1-p))
                grad = -(target.data / p - (1 - target.data) / (1 - p))

                # Apply reduction gradient
                if self.reduction == 'mean':
                    grad = grad / target.data.size
                elif self.reduction == 'none':
                    grad = grad * out.grad

                if predicted.grad is None:
                    predicted.grad = grad
                else:
                    predicted.grad += grad

        out._backward = _backward
        return out

    def __repr__(self):
        return f"BCELoss(reduction='{self.reduction}')"


class BCEWithLogitsLoss(Module):
    """
    Binary Cross Entropy with Logits Loss.

    Combines sigmoid activation and BCE loss for numerical stability.
    Expects raw logits as input (not probabilities).

    Args:
        reduction (str): Reduction method: 'mean', 'sum', or 'none'. Default: 'mean'

    Example:
        >>> criterion = BCEWithLogitsLoss()
        >>> logits = Tensor([[2.0], [-1.0], [0.5]])  # Raw scores
        >>> target = Tensor([[1.0], [0.0], [1.0]])
        >>> loss = criterion(logits, target)
    """

    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        assert reduction in ['mean', 'sum', 'none'], "Reduction must be 'mean', 'sum', or 'none'"
        self.reduction = reduction

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            logits (Tensor): Raw model outputs
            target (Tensor): Ground truth binary labels

        Returns:
            Tensor: Loss value
        """
        # Convert target to Tensor if needed
        if not isinstance(target, Tensor):
            target = Tensor(target)

        # Use log-sum-exp trick for numerical stability
        # BCE with logits: max(x, 0) - x * y + log(1 + exp(-abs(x)))
        max_val = np.maximum(logits.data, 0)
        loss_val = max_val - logits.data * target.data + np.log(1 + np.exp(-np.abs(logits.data)))

        # Apply reduction
        if self.reduction == 'mean':
            loss_value = np.mean(loss_val)
        elif self.reduction == 'sum':
            loss_value = np.sum(loss_val)
        else:
            loss_value = loss_val

        out = Tensor(loss_value, requires_grad=logits.requires_grad,
                    _children=(logits,), _op='bce_with_logits')

        def _backward():
            if logits.requires_grad:
                # Gradient: sigmoid(logits) - target
                sigmoid_val = 1 / (1 + np.exp(-logits.data))
                grad = sigmoid_val - target.data

                # Apply reduction gradient
                if self.reduction == 'mean':
                    grad = grad / target.data.size
                elif self.reduction == 'none':
                    grad = grad * out.grad

                if logits.grad is None:
                    logits.grad = grad
                else:
                    logits.grad += grad

        out._backward = _backward
        return out

    def __repr__(self):
        return f"BCEWithLogitsLoss(reduction='{self.reduction}')"
