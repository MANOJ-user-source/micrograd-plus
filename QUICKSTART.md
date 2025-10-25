# Quick Start Guide

Get up and running with MicroGrad-Plus in 5 minutes!

---

## Installation

```bash
cd micrograd-plus
pip install numpy
```

---

## Test Your Installation

Run the tests to make sure everything works:

```bash
# Test core tensor operations
python tests/test_tensor.py

# Test neural network layers
python tests/test_nn.py
```

You should see all tests pass with ✓ marks.

---

## Run Examples

### 1. Simple Linear Regression (2 minutes)

```bash
python examples/simple_regression.py
```

**What it does:** Learns the function y = 3x + 2 from noisy data.

**Expected output:**
```
Learned Parameters:
Weight (should be ~3.0): 2.9876
Bias (should be ~2.0): 2.0134
```

### 2. XOR Problem (1 minute)

```bash
python examples/xor_problem.py
```

**What it does:** Learns the XOR function (non-linear classification).

**Expected output:** All 4 XOR cases correctly predicted.

### 3. MNIST Classification (5 minutes)

```bash
python examples/mnist_classifier.py
```

**What it does:** Trains a neural network to classify handwritten digits.

**Expected output:** ~85-95% test accuracy.

---

## Your First Model (Copy-Paste Ready)

Create a file `my_first_model.py`:

```python
import sys
sys.path.append('path/to/micrograd-plus')  # Adjust path

import numpy as np
from micrograd import Tensor
from micrograd.nn import Linear, Sequential, ReLU
from micrograd.optim import Adam
from micrograd.nn.losses import MSELoss

# Generate some data
np.random.seed(42)
X = np.random.randn(100, 5).astype(np.float32)
y = np.sum(X, axis=1, keepdims=True).astype(np.float32)  # y = sum of features

# Create model
model = Sequential(
    Linear(5, 10),
    ReLU(),
    Linear(10, 1)
)

# Setup training
optimizer = Adam(model.parameters(), lr=0.01)
criterion = MSELoss()

# Train
print("Training...")
for epoch in range(100):
    # Forward pass
    X_tensor = Tensor(X)
    y_tensor = Tensor(y)

    predictions = model(X_tensor)
    loss = criterion(predictions, y_tensor)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}/100, Loss: {loss.item():.4f}")

print("\nTraining complete!")

# Test
test_input = Tensor(np.array([[1, 2, 3, 4, 5]], dtype=np.float32))
prediction = model(test_input)
print(f"Input: [1, 2, 3, 4, 5]")
print(f"Predicted sum: {prediction.item():.2f}")
print(f"Actual sum: 15.00")
```

Run it:
```bash
python my_first_model.py
```

---

## Common Patterns

### Pattern 1: Binary Classification

```python
from micrograd.nn import Linear, Sequential, ReLU
from micrograd.nn.losses import BCEWithLogitsLoss

model = Sequential(
    Linear(input_size, 64),
    ReLU(),
    Linear(64, 1)  # Single output for binary
)

criterion = BCEWithLogitsLoss()
```

### Pattern 2: Multi-Class Classification

```python
from micrograd.nn.losses import CrossEntropyLoss

model = Sequential(
    Linear(input_size, 128),
    ReLU(),
    Linear(128, num_classes)  # num_classes outputs
)

criterion = CrossEntropyLoss()
```

### Pattern 3: Regression

```python
from micrograd.nn.losses import MSELoss

model = Sequential(
    Linear(input_size, 64),
    ReLU(),
    Linear(64, output_size)
)

criterion = MSELoss()
```

---

## Training Template

Copy this template for any project:

```python
from micrograd import Tensor
from micrograd.nn import Linear, Sequential, ReLU, Dropout
from micrograd.optim import Adam
from micrograd.nn.losses import CrossEntropyLoss
from micrograd.utils import DataLoader, train_test_split, accuracy

# 1. Prepare data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 2. Create model
model = Sequential(
    Linear(input_size, 128),
    ReLU(),
    Dropout(0.5),
    Linear(128, output_size)
)

# 3. Setup training
optimizer = Adam(model.parameters(), lr=0.001)
criterion = CrossEntropyLoss()  # Or MSELoss, BCELoss, etc.

# 4. Training loop
num_epochs = 50
batch_size = 32

for epoch in range(num_epochs):
    # Training
    model.train()
    loader = DataLoader(X_train, y_train, batch_size=batch_size, shuffle=True)

    for batch_X, batch_y in loader:
        optimizer.zero_grad()
        output = model(batch_X)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()

    # Validation
    model.eval()
    val_output = model(Tensor(X_test))
    val_loss = criterion(val_output, Tensor(y_test))
    val_acc = accuracy(val_output, Tensor(y_test))

    print(f"Epoch {epoch+1}/{num_epochs} - "
          f"Loss: {val_loss.item():.4f}, "
          f"Accuracy: {val_acc:.4f}")

# 5. Save model (optional)
from micrograd.utils import save_model
save_model(model, 'my_model.pkl')
```

---

## Next Steps

1. **Read the full README:** [README.md](README.md)
2. **Check API docs:** [docs/API.md](docs/API.md)
3. **Try modifying examples** in `examples/` directory
4. **Build your own project!**

---

## Troubleshooting

### Import Error

**Problem:**
```python
ModuleNotFoundError: No module named 'micrograd'
```

**Solution:**
Add the project to your path:
```python
import sys
sys.path.append('/full/path/to/micrograd-plus')
```

Or install in development mode:
```bash
pip install -e .
```

### Slow Training

**Normal!** This framework runs on CPU only. For faster training:
- Use smaller batch sizes
- Reduce model size
- Use fewer epochs

### Gradient Issues

If gradients are NaN or Inf:
```python
from micrograd.utils import clip_gradients

loss.backward()
clip_gradients(model.parameters(), max_norm=1.0)
optimizer.step()
```

---

## Tips

1. **Always call `optimizer.zero_grad()`** before `loss.backward()`
2. **Use `model.train()` and `model.eval()`** for dropout/batchnorm
3. **Start with a small learning rate** (0.001 for Adam, 0.01 for SGD)
4. **Monitor loss** - it should decrease over time
5. **Test on simple data first** before using real datasets

---

## Need Help?

- Check [README.md](README.md) for detailed documentation
- Read [docs/API.md](docs/API.md) for API reference
- Look at `examples/` for working code
- Open an issue on GitHub

---

**Happy Learning!**

Built with  and NumPy
