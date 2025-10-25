# MicroGrad-Plus

A **production-ready, lightweight deep learning framework** built from scratch in Python with NumPy. No PyTorch, no TensorFlow - just pure implementations of neural networks, automatic differentiation, and optimization algorithms.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-production--ready-brightgreen.svg)

---

## Features

- **Automatic Differentiation**: Full computational graph with reverse-mode autodiff
- **Neural Network Layers**: Linear, Conv2D, BatchNorm, Dropout, and more
- **Activation Functions**: ReLU, Sigmoid, Tanh, Softmax, LeakyReLU, ELU
- **Loss Functions**: MSE, Cross Entropy, Binary Cross Entropy
- **Optimizers**: SGD (with momentum), Adam, RMSprop, AdaGrad
- **Learning Rate Schedulers**: StepLR, ExponentialLR
- **Utilities**: DataLoader, train-test split, early stopping, gradient clipping
- **Well-Documented**: Extensive docstrings and examples
- **Production-Ready**: Clean, tested, human-readable code

---

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [Examples](#examples)
- [API Documentation](#api-documentation)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Why MicroGrad-Plus?](#why-micrograd-plus)
- [Contributing](#contributing)
- [License](#license)

---

## Installation

### Prerequisites

- Python 3.8 or higher
- NumPy

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/micrograd-plus.git
cd micrograd-plus

# Install dependencies
pip install numpy

# Install in development mode (optional)
pip install -e .
```

---

## Quick Start

### Simple Linear Regression

```python
from micrograd import Tensor
from micrograd.nn import Linear
from micrograd.optim import SGD
from micrograd.nn.losses import MSELoss

# Create data
X = Tensor([[1.0], [2.0], [3.0], [4.0]])
y = Tensor([[2.0], [4.0], [6.0], [8.0]])

# Create model
model = Linear(1, 1)

# Setup training
optimizer = SGD(model.parameters(), lr=0.01)
criterion = MSELoss()

# Training loop
for epoch in range(100):
    # Forward pass
    predictions = model(X)
    loss = criterion(predictions, y)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
```

### Neural Network for Classification

```python
from micrograd import Tensor
from micrograd.nn import Linear, Sequential, ReLU
from micrograd.optim import Adam
from micrograd.nn.losses import CrossEntropyLoss

# Create model
model = Sequential(
    Linear(784, 128),
    ReLU(),
    Linear(128, 64),
    ReLU(),
    Linear(64, 10)
)

# Setup training
optimizer = Adam(model.parameters(), lr=0.001)
criterion = CrossEntropyLoss()

# Training loop
for epoch in range(num_epochs):
    for batch_X, batch_y in dataloader:
        # Forward pass
        logits = model(batch_X)
        loss = criterion(logits, batch_y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

---

## Architecture

### Core Components

#### 1. **Tensor** (`micrograd/tensor.py`)
The fundamental building block - a multi-dimensional array with automatic differentiation capabilities.

```python
x = Tensor([1, 2, 3], requires_grad=True)
y = x ** 2
z = y.sum()
z.backward()  # Computes gradients
print(x.grad)  # [2, 4, 6]
```

#### 2. **Neural Network Layers** (`micrograd/nn/layers.py`)

- **Linear**: Fully connected layer
- **Conv2D**: 2D convolutional layer
- **BatchNorm1D**: Batch normalization
- **Dropout**: Regularization layer
- **Flatten**: Reshape layer
- **Sequential**: Container for stacking layers

#### 3. **Activation Functions** (`micrograd/nn/activations.py`)

- ReLU, LeakyReLU, ELU
- Sigmoid, Tanh
- Softmax

#### 4. **Loss Functions** (`micrograd/nn/losses.py`)

- MSELoss (regression)
- CrossEntropyLoss (classification)
- BCELoss, BCEWithLogitsLoss (binary classification)

#### 5. **Optimizers** (`micrograd/optim.py`)

- **SGD**: Stochastic Gradient Descent (with momentum)
- **Adam**: Adaptive Moment Estimation
- **RMSprop**: Root Mean Square Propagation
- **AdaGrad**: Adaptive Gradient Algorithm

#### 6. **Utilities** (`micrograd/utils.py`)

- DataLoader: Batching and shuffling
- train_test_split: Data splitting
- Early stopping: Prevent overfitting
- Gradient clipping: Stabilize training
- Model save/load: Persist models

---

## Examples

### 1. Linear Regression

```bash
python examples/simple_regression.py
```

Demonstrates:
- Basic tensor operations
- Simple model training
- Gradient descent optimization

### 2. XOR Problem

```bash
python examples/xor_problem.py
```

Demonstrates:
- Non-linear decision boundaries
- Multi-layer networks
- Binary classification

### 3. MNIST Digit Classification

```bash
python examples/mnist_classifier.py
```

Demonstrates:
- Multi-class classification
- Dropout regularization
- Adam optimizer
- Batch training

---

## API Documentation

### Tensor Operations

```python
# Creation
x = Tensor([1, 2, 3], requires_grad=True)
x = zeros(3, 4)
x = randn(2, 3)

# Arithmetic
z = x + y
z = x * y
z = x @ y  # Matrix multiplication
z = x ** 2

# Shape operations
z = x.reshape(2, 3)
z = x.transpose()
z = x.T

# Reductions
z = x.sum()
z = x.mean()

# Activations
z = x.relu()
z = x.sigmoid()
z = x.tanh()

# Autograd
z.backward()
print(x.grad)
```

### Building Models

```python
from micrograd.nn import Module, Linear, ReLU

class MyModel(Module):
    def __init__(self):
        super().__init__()
        self.fc1 = Linear(784, 128)
        self.relu = ReLU()
        self.fc2 = Linear(128, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

model = MyModel()
output = model(input_tensor)
```

### Training

```python
from micrograd.optim import Adam
from micrograd.nn.losses import CrossEntropyLoss
from micrograd.utils import DataLoader

# Setup
optimizer = Adam(model.parameters(), lr=0.001)
criterion = CrossEntropyLoss()
dataloader = DataLoader(X, y, batch_size=32, shuffle=True)

# Training loop
for epoch in range(num_epochs):
    for batch_X, batch_y in dataloader:
        # Forward
        output = model(batch_X)
        loss = criterion(output, batch_y)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

---

## Testing

Run unit tests to verify everything works:

```bash
# Test tensor operations
python tests/test_tensor.py

# Test neural network layers
python tests/test_nn.py
```

All tests should pass with ✓ marks.

---

## Project Structure

```
micrograd-plus/
├── micrograd/
│   ├── __init__.py           # Package initialization
│   ├── tensor.py             # Core Tensor class with autograd
│   ├── optim.py              # Optimization algorithms
│   ├── utils.py              # Utility functions
│   └── nn/
│       ├── __init__.py       # Neural network package
│       ├── module.py         # Base Module class
│       ├── layers.py         # Layer implementations
│       ├── activations.py    # Activation functions
│       └── losses.py         # Loss functions
├── examples/
│   ├── simple_regression.py  # Linear regression example
│   ├── xor_problem.py        # XOR classification
│   └── mnist_classifier.py   # MNIST digit classification
├── tests/
│   ├── test_tensor.py        # Tensor unit tests
│   └── test_nn.py            # Neural network tests
├── docs/
│   └── API.md                # Detailed API documentation
├── README.md                 # This file
├── setup.py                  # Package setup
└── requirements.txt          # Dependencies
```

---

## Why MicroGrad-Plus?

### Educational Value

- **Understand Deep Learning**: See exactly how neural networks work under the hood
- **Autograd Demystified**: Learn how automatic differentiation is implemented
- **Clean Code**: Production-quality, well-documented Python code
- **No Black Boxes**: Every line of code is readable and understandable

### Resume/Portfolio Project

Perfect for showcasing:
- **Deep Learning Knowledge**: Demonstrates understanding of fundamentals
- **Software Engineering**: Clean architecture, testing, documentation
- **Mathematical Depth**: Implements backpropagation, optimization algorithms
- **Production Quality**: Not a toy project - actually works!

### Features Other Frameworks Don't Show You

- **Computational Graph**: See how operations build a graph for backprop
- **Gradient Flow**: Understand how gradients propagate through layers
- **Optimizer Internals**: Learn what Adam, RMSprop actually do
- **Broadcasting**: See how NumPy broadcasting works with gradients

---

## Key Highlights

###  No External ML Libraries
- Built with **only NumPy** for numerical operations
- No PyTorch, TensorFlow, or Keras dependencies
- Pure Python implementations

### Production-Ready Code
- Comprehensive error handling
- Extensive documentation
- Type hints for clarity
- Unit tests for reliability

###  Human-Readable
- Clear variable names
- Detailed comments
- Example usage in docstrings
- Step-by-step examples

### Mathematically Accurate
- Correct gradient computations
- Numerical stability considerations
- Broadcasting handled properly
- Tested against known results

---

## Performance Considerations

### What This Framework Is Good For

-  Learning and understanding deep learning
-  Small to medium datasets (< 100K samples)
-  Prototyping and experimentation
-  Educational demonstrations
-  Interview projects and portfolios

### What To Use Instead For Production

For large-scale production systems, use:
- **PyTorch**: Dynamic graphs, GPU acceleration
- **TensorFlow**: Distributed training, mobile deployment
- **JAX**: High-performance numerical computing

MicroGrad-Plus is optimized for **clarity and learning**, not maximum performance.

---

## Common Issues & Solutions

### Issue: Slow Training

**Solution**: This framework uses CPU-only NumPy. For faster training:
- Use smaller batch sizes
- Reduce model size
- Use simpler datasets
- Consider this normal for educational implementations

### Issue: Memory Usage

**Solution**: Computational graph stores all intermediate values
- Call `zero_grad()` regularly
- Use smaller batches
- Delete unused tensors

### Issue: Gradient Exploding/Vanishing

**Solution**: Use proper techniques:
```python
from micrograd.utils import clip_gradients

loss.backward()
clip_gradients(model.parameters(), max_norm=1.0)
optimizer.step()
```

---

## Future Enhancements

Potential additions (great for contributors!):

- [ ] GPU support via CuPy
- [ ] More layer types (LSTM, GRU, Attention)
- [ ] Data augmentation utilities
- [ ] Visualization tools (plot graphs, activations)
- [ ] Model export (ONNX format)
- [ ] Mixed precision training
- [ ] Distributed training support

---

## Contributing

Contributions are welcome! This project is perfect for:

- Adding new optimizers or layers
- Improving documentation
- Adding more examples
- Optimizing performance
- Writing tutorials

### How to Contribute

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Add tests for new features
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## Acknowledgments

- Inspired by Andrej Karpathy's **micrograd**
- Built for educational purposes and portfolio demonstration
- Implements concepts from CS231n and other DL courses

---

## Contact

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- Email: your.email@example.com

---

## Star History

If you find this project helpful, please consider giving it a star!

---

**Built with  and NumPy**

*Last Updated: 2025*
