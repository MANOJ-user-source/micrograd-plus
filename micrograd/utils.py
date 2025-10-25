"""
Utility Functions.

This module provides utilities for data loading, model management,
and other helper functions.
"""

import numpy as np
import pickle
from typing import List, Tuple, Iterator
from .tensor import Tensor


class DataLoader:
    """
    Data loader for batching and shuffling datasets.

    Args:
        X (np.ndarray or Tensor): Input data
        y (np.ndarray or Tensor): Target data
        batch_size (int): Size of each batch. Default: 32
        shuffle (bool): Whether to shuffle data each epoch. Default: True

    Example:
        >>> X = np.random.randn(1000, 784)
        >>> y = np.random.randint(0, 10, 1000)
        >>> loader = DataLoader(X, y, batch_size=32, shuffle=True)
        >>> for batch_X, batch_y in loader:
        ...     # Training code here
        ...     pass
    """

    def __init__(self, X, y, batch_size: int = 32, shuffle: bool = True):
        # Convert to numpy if Tensor
        self.X = X.numpy() if isinstance(X, Tensor) else np.array(X)
        self.y = y.numpy() if isinstance(y, Tensor) else np.array(y)

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n_samples = len(self.X)
        self.n_batches = (self.n_samples + batch_size - 1) // batch_size

    def __iter__(self) -> Iterator[Tuple[Tensor, Tensor]]:
        """
        Iterate over batches.

        Yields:
            Tuple of (batch_X, batch_y) as Tensors
        """
        indices = np.arange(self.n_samples)

        if self.shuffle:
            np.random.shuffle(indices)

        for i in range(0, self.n_samples, self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            batch_X = Tensor(self.X[batch_indices])
            batch_y = Tensor(self.y[batch_indices])
            yield batch_X, batch_y

    def __len__(self) -> int:
        """Return number of batches."""
        return self.n_batches


def train_test_split(X, y, test_size: float = 0.2, shuffle: bool = True, random_seed: int = None):
    """
    Split data into training and testing sets.

    Args:
        X: Input data
        y: Target data
        test_size (float): Proportion of data for testing. Default: 0.2
        shuffle (bool): Whether to shuffle before splitting. Default: True
        random_seed (int): Random seed for reproducibility. Default: None

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)

    Example:
        >>> X = np.random.randn(1000, 784)
        >>> y = np.random.randint(0, 10, 1000)
        >>> X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    # Convert to numpy if Tensor
    X = X.numpy() if isinstance(X, Tensor) else np.array(X)
    y = y.numpy() if isinstance(y, Tensor) else np.array(y)

    n_samples = len(X)
    n_test = int(n_samples * test_size)

    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)

    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def save_model(model, filepath: str):
    """
    Save model parameters to file.

    Args:
        model: Model with parameters() method
        filepath (str): Path to save file

    Example:
        >>> save_model(model, 'model_weights.pkl')
    """
    params = {}
    for i, param in enumerate(model.parameters()):
        params[f'param_{i}'] = param.data

    with open(filepath, 'wb') as f:
        pickle.dump(params, f)


def load_model(model, filepath: str):
    """
    Load model parameters from file.

    Args:
        model: Model to load parameters into
        filepath (str): Path to saved file

    Example:
        >>> load_model(model, 'model_weights.pkl')
    """
    with open(filepath, 'rb') as f:
        params = pickle.load(f)

    model_params = model.parameters()
    for i, param in enumerate(model_params):
        param.data = params[f'param_{i}']


def accuracy(predictions: Tensor, targets: Tensor) -> float:
    """
    Calculate classification accuracy.

    Args:
        predictions (Tensor): Model predictions (logits or probabilities)
        targets (Tensor): Ground truth class indices

    Returns:
        float: Accuracy between 0 and 1

    Example:
        >>> predictions = Tensor([[0.1, 0.9], [0.8, 0.2]])
        >>> targets = Tensor([1, 0])
        >>> acc = accuracy(predictions, targets)  # Returns 1.0
    """
    pred_np = predictions.numpy() if isinstance(predictions, Tensor) else predictions
    targets_np = targets.numpy() if isinstance(targets, Tensor) else targets

    # Get predicted class (argmax)
    if pred_np.ndim > 1:
        pred_classes = np.argmax(pred_np, axis=1)
    else:
        pred_classes = pred_np

    return np.mean(pred_classes == targets_np)


def one_hot_encode(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """
    Convert class indices to one-hot encoded vectors.

    Args:
        labels (np.ndarray): Class indices
        num_classes (int): Total number of classes

    Returns:
        np.ndarray: One-hot encoded array

    Example:
        >>> labels = np.array([0, 1, 2, 1])
        >>> one_hot = one_hot_encode(labels, num_classes=3)
        >>> # Returns: [[1,0,0], [0,1,0], [0,0,1], [0,1,0]]
    """
    one_hot = np.zeros((labels.size, num_classes))
    one_hot[np.arange(labels.size), labels] = 1
    return one_hot


def normalize(X: np.ndarray, mean=None, std=None) -> Tuple[np.ndarray, float, float]:
    """
    Normalize data to zero mean and unit variance.

    Args:
        X (np.ndarray): Input data
        mean: Mean to use (if None, computed from X)
        std: Standard deviation to use (if None, computed from X)

    Returns:
        Tuple of (normalized_X, mean, std)

    Example:
        >>> X = np.random.randn(1000, 784)
        >>> X_norm, mean, std = normalize(X)
    """
    if mean is None:
        mean = np.mean(X, axis=0)
    if std is None:
        std = np.std(X, axis=0)

    # Avoid division by zero
    std = np.where(std == 0, 1, std)

    X_normalized = (X - mean) / std
    return X_normalized, mean, std


class EarlyStopping:
    """
    Early stopping to stop training when validation loss stops improving.

    Args:
        patience (int): Number of epochs to wait before stopping. Default: 10
        min_delta (float): Minimum change to qualify as improvement. Default: 0
        restore_best_weights (bool): Whether to restore model to best weights. Default: True

    Example:
        >>> early_stopping = EarlyStopping(patience=10)
        >>> for epoch in range(num_epochs):
        ...     val_loss = validate(model)
        ...     if early_stopping(val_loss, model):
        ...         print("Early stopping triggered")
        ...         break
    """

    def __init__(self, patience: int = 10, min_delta: float = 0,
                 restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights

        self.best_loss = None
        self.best_weights = None
        self.counter = 0
        self.should_stop = False

    def __call__(self, val_loss: float, model=None) -> bool:
        """
        Check if training should stop.

        Args:
            val_loss (float): Current validation loss
            model: Model to save weights from (if restore_best_weights=True)

        Returns:
            bool: True if training should stop
        """
        if self.best_loss is None:
            self.best_loss = val_loss
            if self.restore_best_weights and model is not None:
                self.best_weights = [p.data.copy() for p in model.parameters()]
        elif val_loss < self.best_loss - self.min_delta:
            # Improvement
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights and model is not None:
                self.best_weights = [p.data.copy() for p in model.parameters()]
        else:
            # No improvement
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                # Restore best weights
                if self.restore_best_weights and model is not None and self.best_weights is not None:
                    for param, best_weight in zip(model.parameters(), self.best_weights):
                        param.data = best_weight.copy()

        return self.should_stop


def get_batches(X, y, batch_size: int):
    """
    Simple batch generator (alternative to DataLoader).

    Args:
        X: Input data
        y: Target data
        batch_size (int): Batch size

    Yields:
        Tuple of (batch_X, batch_y)

    Example:
        >>> for batch_X, batch_y in get_batches(X, y, batch_size=32):
        ...     # Training code
        ...     pass
    """
    n_samples = len(X)
    for i in range(0, n_samples, batch_size):
        batch_X = X[i:i + batch_size]
        batch_y = y[i:i + batch_size]
        yield batch_X, batch_y


def clip_gradients(parameters: List[Tensor], max_norm: float = 1.0):
    """
    Clip gradients by global norm to prevent exploding gradients.

    Args:
        parameters (list): List of parameters with gradients
        max_norm (float): Maximum allowed norm. Default: 1.0

    Example:
        >>> loss.backward()
        >>> clip_gradients(model.parameters(), max_norm=1.0)
        >>> optimizer.step()
    """
    # Compute total norm
    total_norm = 0
    for param in parameters:
        if param.grad is not None:
            total_norm += np.sum(param.grad ** 2)
    total_norm = np.sqrt(total_norm)

    # Clip gradients
    if total_norm > max_norm:
        clip_coef = max_norm / (total_norm + 1e-6)
        for param in parameters:
            if param.grad is not None:
                param.grad *= clip_coef


class ProgressBar:
    """
    Simple progress bar for training loops.

    Args:
        total (int): Total number of iterations
        desc (str): Description prefix. Default: ""

    Example:
        >>> pbar = ProgressBar(total=100, desc="Training")
        >>> for i in range(100):
        ...     # Training code
        ...     pbar.update(1, loss=loss_value, acc=acc_value)
    """

    def __init__(self, total: int, desc: str = ""):
        self.total = total
        self.desc = desc
        self.current = 0
        self.metrics = {}

    def update(self, n: int = 1, **kwargs):
        """
        Update progress bar.

        Args:
            n (int): Number of steps to increment
            **kwargs: Metrics to display
        """
        self.current += n
        self.metrics.update(kwargs)

        # Calculate progress
        progress = self.current / self.total
        bar_length = 30
        filled_length = int(bar_length * progress)
        bar = '=' * filled_length + '-' * (bar_length - filled_length)

        # Format metrics
        metrics_str = ' '.join([f'{k}={v:.4f}' for k, v in self.metrics.items()])

        # Print progress
        print(f'\r{self.desc} [{bar}] {self.current}/{self.total} {metrics_str}', end='', flush=True)

        if self.current >= self.total:
            print()  # New line at completion
