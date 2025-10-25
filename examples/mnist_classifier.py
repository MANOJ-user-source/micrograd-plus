"""
MNIST Digit Classification Example.

This example demonstrates building a neural network classifier for MNIST digits.
Note: You'll need to download MNIST data separately or use sklearn's digit dataset.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from micrograd import Tensor
from micrograd.nn import Linear, Sequential, ReLU, Dropout, Softmax
from micrograd.optim import Adam
from micrograd.nn.losses import CrossEntropyLoss
from micrograd.utils import DataLoader, train_test_split, accuracy


def load_digits_dataset():
    """
    Load sklearn's digits dataset as a substitute for MNIST.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    try:
        from sklearn.datasets import load_digits
        from sklearn.preprocessing import StandardScaler

        print("Loading sklearn digits dataset...")
        digits = load_digits()
        X = digits.data.astype(np.float32)
        y = digits.target.astype(np.int32)

        # Normalize features
        scaler = StandardScaler()
        X = scaler.fit_transform(X).astype(np.float32)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_seed=42)

        print(f"Dataset loaded: {X_train.shape[0]} training, {X_test.shape[0]} test samples")
        print(f"Input features: {X.shape[1]}, Classes: {len(np.unique(y))}")

        return X_train, X_test, y_train, y_test

    except ImportError:
        print("sklearn not found. Using synthetic data...")
        return load_synthetic_data()


def load_synthetic_data():
    """
    Create synthetic classification data for demonstration.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    np.random.seed(42)
    n_samples = 1000
    n_features = 64
    n_classes = 10

    # Generate random data
    X = np.random.randn(n_samples, n_features).astype(np.float32)
    y = np.random.randint(0, n_classes, n_samples).astype(np.int32)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_seed=42)

    return X_train, X_test, y_train, y_test


class DigitClassifier:
    """
    Multi-layer neural network for digit classification.

    Architecture:
        Input (64) -> Linear(128) -> ReLU -> Dropout(0.3)
                   -> Linear(64) -> ReLU -> Dropout(0.3)
                   -> Linear(10) -> Output

    Args:
        input_size (int): Number of input features
        hidden_size1 (int): Size of first hidden layer. Default: 128
        hidden_size2 (int): Size of second hidden layer. Default: 64
        num_classes (int): Number of output classes. Default: 10
        dropout_rate (float): Dropout probability. Default: 0.3
    """

    def __init__(self, input_size=64, hidden_size1=128, hidden_size2=64,
                 num_classes=10, dropout_rate=0.3):
        self.fc1 = Linear(input_size, hidden_size1)
        self.relu1 = ReLU()
        self.dropout1 = Dropout(dropout_rate)

        self.fc2 = Linear(hidden_size1, hidden_size2)
        self.relu2 = ReLU()
        self.dropout2 = Dropout(dropout_rate)

        self.fc3 = Linear(hidden_size2, num_classes)

    def __call__(self, x):
        """Forward pass."""
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)

        x = self.fc3(x)
        return x

    def parameters(self):
        """Return all trainable parameters."""
        params = []
        params.extend(self.fc1.parameters())
        params.extend(self.fc2.parameters())
        params.extend(self.fc3.parameters())
        return params

    def train(self):
        """Set to training mode."""
        self.dropout1.train()
        self.dropout2.train()

    def eval(self):
        """Set to evaluation mode."""
        self.dropout1.eval()
        self.dropout2.eval()


def train_epoch(model, train_loader, optimizer, criterion):
    """
    Train for one epoch.

    Args:
        model: Neural network model
        train_loader: DataLoader for training data
        optimizer: Optimizer
        criterion: Loss function

    Returns:
        Tuple of (average_loss, accuracy)
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_X, batch_y in train_loader:
        # Forward pass
        logits = model(batch_X)
        loss = criterion(logits, batch_y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Calculate accuracy
        total_loss += loss.item()
        correct += accuracy(logits, batch_y) * len(batch_y.data)
        total += len(batch_y.data)

    avg_loss = total_loss / len(train_loader)
    avg_acc = correct / total

    return avg_loss, avg_acc


def evaluate(model, X_test, y_test, criterion):
    """
    Evaluate model on test data.

    Args:
        model: Neural network model
        X_test: Test inputs
        y_test: Test targets
        criterion: Loss function

    Returns:
        Tuple of (loss, accuracy)
    """
    model.eval()

    test_X = Tensor(X_test)
    test_y = Tensor(y_test)

    logits = model(test_X)
    loss = criterion(logits, test_y)
    acc = accuracy(logits, test_y)

    return loss.item(), acc


def main():
    print("=" * 70)
    print("MNIST Digit Classification with MicroGrad-Plus")
    print("=" * 70)
    print()

    # Load data
    X_train, X_test, y_train, y_test = load_digits_dataset()
    print()

    # Model parameters
    input_size = X_train.shape[1]
    num_classes = len(np.unique(y_train))

    # Create model
    print("Creating model...")
    model = DigitClassifier(
        input_size=input_size,
        hidden_size1=128,
        hidden_size2=64,
        num_classes=num_classes,
        dropout_rate=0.3
    )

    total_params = sum(p.size for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    print()

    # Create optimizer and loss
    optimizer = Adam(model.parameters(), lr=0.001)
    criterion = CrossEntropyLoss()

    # Training configuration
    num_epochs = 50
    batch_size = 32

    print("=" * 70)
    print("Training Configuration:")
    print("=" * 70)
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Optimizer: Adam (lr=0.001)")
    print(f"Loss: CrossEntropyLoss")
    print("=" * 70)
    print()

    # Training loop
    print("Starting training...")
    print()

    best_test_acc = 0

    for epoch in range(num_epochs):
        # Create data loader for this epoch
        train_loader = DataLoader(X_train, y_train, batch_size=batch_size, shuffle=True)

        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion)

        # Evaluate
        if (epoch + 1) % 5 == 0:
            test_loss, test_acc = evaluate(model, X_test, y_test, criterion)

            print(f"Epoch [{epoch+1:3d}/{num_epochs}] | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                  f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")

            if test_acc > best_test_acc:
                best_test_acc = test_acc
        else:
            print(f"Epoch [{epoch+1:3d}/{num_epochs}] | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")

    print()
    print("=" * 70)
    print(f"Training Complete! Best Test Accuracy: {best_test_acc:.4f} ({best_test_acc*100:.2f}%)")
    print("=" * 70)
    print()

    # Final evaluation
    print("Final Evaluation:")
    final_loss, final_acc = evaluate(model, X_test, y_test, criterion)
    print(f"Test Loss: {final_loss:.4f}")
    print(f"Test Accuracy: {final_acc:.4f} ({final_acc*100:.2f}%)")
    print()

    # Sample predictions
    print("=" * 70)
    print("Sample Predictions:")
    print("=" * 70)

    model.eval()
    sample_indices = np.random.choice(len(X_test), 10, replace=False)
    sample_X = Tensor(X_test[sample_indices])
    sample_y = y_test[sample_indices]

    predictions = model(sample_X)
    pred_classes = np.argmax(predictions.data, axis=1)

    for i, (pred, true) in enumerate(zip(pred_classes, sample_y)):
        status = "[CORRECT]" if pred == true else "[WRONG]"
        print(f"Sample {i+1}: Predicted={pred}, True={true} {status}")

    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
