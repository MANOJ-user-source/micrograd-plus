# MicroGrad-Plus API Documentation

Complete API reference for all modules, classes, and functions.

---

## Table of Contents

1. [Tensor](#tensor)
2. [Neural Network Layers](#neural-network-layers)
3. [Activation Functions](#activation-functions)
4. [Loss Functions](#loss-functions)
5. [Optimizers](#optimizers)
6. [Utilities](#utilities)

---

## Tensor

### Class: `Tensor`

Multi-dimensional array with automatic differentiation.

**Constructor:**
```python
Tensor(data, requires_grad=False, _children=(), _op='')
```

**Parameters:**
- `data`: Input data (list, numpy array, or scalar)
- `requires_grad` (bool): Enable gradient tracking
- `_children` (tuple): Parent tensors (internal use)
- `_op` (str): Operation name (internal use)

**Properties:**
- `shape`: Tensor shape
- `ndim`: Number of dimensions
- `size`: Total number of elements
- `data`: Underlying numpy array
- `grad`: Gradient (populated after backward())
- `T`: Transpose (for 2D tensors)

**Methods:**

#### Arithmetic Operations
```python
z = x + y          # Addition
z = x - y          # Subtraction
z = x * y          # Element-wise multiplication
z = x / y          # Element-wise division
z = x ** n         # Power
z = -x             # Negation
```

#### Matrix Operations
```python
z = x @ y          # Matrix multiplication
z = x.matmul(y)    # Matrix multiplication (alternative)
```

#### Shape Operations
```python
z = x.reshape(*shape)
z = x.transpose(*axes)
z = x.T
```

#### Reduction Operations
```python
z = x.sum(axis=None, keepdims=False)
z = x.mean(axis=None, keepdims=False)
```

#### Activation Functions
```python
z = x.relu()
z = x.sigmoid()
z = x.tanh()
```

#### Autograd
```python
x.backward()        # Compute gradients
x.zero_grad()       # Reset gradients
x.detach()          # Detach from graph
```

#### Utility
```python
array = x.numpy()   # Get numpy array
scalar = x.item()   # Get Python scalar
copy = x.copy()     # Create copy
```

### Factory Functions

```python
zeros(*shape, requires_grad=False)
ones(*shape, requires_grad=False)
randn(*shape, requires_grad=False)
rand(*shape, requires_grad=False)
arange(start, stop=None, step=1, requires_grad=False)
```

---

## Neural Network Layers

### Class: `Module`

Base class for all neural network modules.

**Methods:**
```python
forward(*args, **kwargs)    # Forward pass (must override)
parameters()                # Get all parameters
zero_grad()                 # Zero all gradients
train()                     # Set to training mode
eval()                      # Set to evaluation mode
```

### Class: `Linear`

Fully connected layer.

**Constructor:**
```python
Linear(in_features, out_features, bias=True)
```

**Parameters:**
- `in_features` (int): Input size
- `out_features` (int): Output size
- `bias` (bool): Use bias term

**Example:**
```python
layer = Linear(784, 128)
output = layer(input)  # (batch, 784) -> (batch, 128)
```

### Class: `Conv2D`

2D convolutional layer.

**Constructor:**
```python
Conv2D(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True)
```

**Parameters:**
- `in_channels` (int): Input channels
- `out_channels` (int): Output channels
- `kernel_size` (int or tuple): Kernel size
- `stride` (int): Stride
- `padding` (int): Padding
- `bias` (bool): Use bias term

**Example:**
```python
conv = Conv2D(3, 64, kernel_size=3, padding=1)
output = conv(input)  # (batch, 3, 28, 28) -> (batch, 64, 28, 28)
```

### Class: `BatchNorm1D`

Batch normalization for 1D data.

**Constructor:**
```python
BatchNorm1D(num_features, eps=1e-5, momentum=0.1)
```

**Example:**
```python
bn = BatchNorm1D(128)
output = bn(input)
```

### Class: `Dropout`

Dropout regularization.

**Constructor:**
```python
Dropout(p=0.5)
```

**Parameters:**
- `p` (float): Dropout probability [0, 1)

**Example:**
```python
dropout = Dropout(p=0.5)
output = dropout(input)  # Zeros ~50% of values during training
```

### Class: `Flatten`

Flatten multi-dimensional input.

**Constructor:**
```python
Flatten(start_dim=1)
```

**Example:**
```python
flatten = Flatten()
output = flatten(input)  # (batch, 3, 28, 28) -> (batch, 2352)
```

### Class: `Sequential`

Sequential container for layers.

**Constructor:**
```python
Sequential(*layers)
```

**Example:**
```python
model = Sequential(
    Linear(784, 256),
    ReLU(),
    Dropout(0.5),
    Linear(256, 10)
)
```

---

## Activation Functions

### Class: `ReLU`

Rectified Linear Unit.

**Formula:** `f(x) = max(0, x)`

```python
relu = ReLU()
output = relu(input)
```

### Class: `LeakyReLU`

Leaky ReLU with negative slope.

**Constructor:**
```python
LeakyReLU(alpha=0.01)
```

**Formula:** `f(x) = x if x > 0 else alpha * x`

### Class: `Sigmoid`

Sigmoid activation.

**Formula:** `f(x) = 1 / (1 + exp(-x))`

```python
sigmoid = Sigmoid()
output = sigmoid(input)
```

### Class: `Tanh`

Hyperbolic tangent.

**Formula:** `f(x) = tanh(x)`

```python
tanh = Tanh()
output = tanh(input)
```

### Class: `Softmax`

Softmax activation.

**Constructor:**
```python
Softmax(dim=-1)
```

**Example:**
```python
softmax = Softmax(dim=-1)
probs = softmax(logits)  # Convert to probabilities
```

### Class: `ELU`

Exponential Linear Unit.

**Constructor:**
```python
ELU(alpha=1.0)
```

---

## Loss Functions

### Class: `MSELoss`

Mean Squared Error loss.

**Constructor:**
```python
MSELoss(reduction='mean')
```

**Parameters:**
- `reduction` (str): 'mean', 'sum', or 'none'

**Example:**
```python
criterion = MSELoss()
loss = criterion(predictions, targets)
```

### Class: `CrossEntropyLoss`

Cross Entropy loss for classification.

**Constructor:**
```python
CrossEntropyLoss(reduction='mean')
```

**Input:**
- `logits`: Raw model outputs (not probabilities)
- `targets`: Class indices

**Example:**
```python
criterion = CrossEntropyLoss()
loss = criterion(logits, targets)
```

### Class: `BCELoss`

Binary Cross Entropy loss.

**Constructor:**
```python
BCELoss(reduction='mean')
```

**Input:**
- `predicted`: Probabilities [0, 1]
- `target`: Binary labels

**Example:**
```python
criterion = BCELoss()
loss = criterion(predicted_probs, targets)
```

### Class: `BCEWithLogitsLoss`

BCE with logits for numerical stability.

**Constructor:**
```python
BCEWithLogitsLoss(reduction='mean')
```

**Input:**
- `logits`: Raw model outputs
- `target`: Binary labels

**Example:**
```python
criterion = BCEWithLogitsLoss()
loss = criterion(logits, targets)
```

---

## Optimizers

### Class: `Optimizer`

Base class for optimizers.

**Methods:**
```python
step()          # Perform optimization step
zero_grad()     # Zero gradients
```

### Class: `SGD`

Stochastic Gradient Descent.

**Constructor:**
```python
SGD(parameters, lr=0.01, momentum=0.0, weight_decay=0.0)
```

**Parameters:**
- `parameters` (list): Model parameters
- `lr` (float): Learning rate
- `momentum` (float): Momentum factor
- `weight_decay` (float): L2 regularization

**Example:**
```python
optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9)
```

### Class: `Adam`

Adam optimizer.

**Constructor:**
```python
Adam(parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
```

**Parameters:**
- `parameters` (list): Model parameters
- `lr` (float): Learning rate
- `betas` (tuple): Coefficients for moment estimates
- `eps` (float): Numerical stability term
- `weight_decay` (float): L2 regularization

**Example:**
```python
optimizer = Adam(model.parameters(), lr=0.001)
```

### Class: `RMSprop`

RMSprop optimizer.

**Constructor:**
```python
RMSprop(parameters, lr=0.01, alpha=0.99, eps=1e-8, weight_decay=0.0)
```

**Example:**
```python
optimizer = RMSprop(model.parameters(), lr=0.01)
```

### Class: `AdaGrad`

AdaGrad optimizer.

**Constructor:**
```python
AdaGrad(parameters, lr=0.01, eps=1e-8, weight_decay=0.0)
```

### Learning Rate Schedulers

#### Class: `StepLR`

Step decay scheduler.

**Constructor:**
```python
StepLR(optimizer, step_size, gamma=0.1)
```

**Example:**
```python
scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
for epoch in range(num_epochs):
    train()
    scheduler.step()
```

#### Class: `ExponentialLR`

Exponential decay scheduler.

**Constructor:**
```python
ExponentialLR(optimizer, gamma)
```

---

## Utilities

### Class: `DataLoader`

Data batching and shuffling.

**Constructor:**
```python
DataLoader(X, y, batch_size=32, shuffle=True)
```

**Example:**
```python
loader = DataLoader(X, y, batch_size=32, shuffle=True)
for batch_X, batch_y in loader:
    # Training code
    pass
```

### Function: `train_test_split`

Split data into train and test sets.

**Signature:**
```python
train_test_split(X, y, test_size=0.2, shuffle=True, random_seed=None)
```

**Returns:** `(X_train, X_test, y_train, y_test)`

**Example:**
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
```

### Function: `save_model` / `load_model`

Model persistence.

**Signature:**
```python
save_model(model, filepath)
load_model(model, filepath)
```

**Example:**
```python
save_model(model, 'model_weights.pkl')
load_model(model, 'model_weights.pkl')
```

### Function: `accuracy`

Calculate classification accuracy.

**Signature:**
```python
accuracy(predictions, targets) -> float
```

**Example:**
```python
acc = accuracy(model(X_test), y_test)
print(f"Accuracy: {acc:.2%}")
```

### Function: `normalize`

Normalize data to zero mean and unit variance.

**Signature:**
```python
normalize(X, mean=None, std=None) -> (X_norm, mean, std)
```

### Function: `one_hot_encode`

Convert class indices to one-hot vectors.

**Signature:**
```python
one_hot_encode(labels, num_classes) -> np.ndarray
```

### Function: `clip_gradients`

Clip gradients by global norm.

**Signature:**
```python
clip_gradients(parameters, max_norm=1.0)
```

**Example:**
```python
loss.backward()
clip_gradients(model.parameters(), max_norm=1.0)
optimizer.step()
```

### Class: `EarlyStopping`

Early stopping callback.

**Constructor:**
```python
EarlyStopping(patience=10, min_delta=0, restore_best_weights=True)
```

**Example:**
```python
early_stopping = EarlyStopping(patience=10)
for epoch in range(num_epochs):
    val_loss = validate(model)
    if early_stopping(val_loss, model):
        print("Early stopping triggered")
        break
```

### Class: `ProgressBar`

Simple progress bar for training.

**Constructor:**
```python
ProgressBar(total, desc="")
```

**Example:**
```python
pbar = ProgressBar(total=100, desc="Training")
for i in range(100):
    # Training code
    pbar.update(1, loss=loss_value, acc=acc_value)
```

---

## Complete Training Example

```python
from micrograd import Tensor
from micrograd.nn import Linear, Sequential, ReLU, Dropout
from micrograd.optim import Adam, StepLR
from micrograd.nn.losses import CrossEntropyLoss
from micrograd.utils import DataLoader, train_test_split, accuracy, EarlyStopping

# Prepare data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create model
model = Sequential(
    Linear(784, 256),
    ReLU(),
    Dropout(0.5),
    Linear(256, 128),
    ReLU(),
    Dropout(0.5),
    Linear(128, 10)
)

# Setup training
optimizer = Adam(model.parameters(), lr=0.001)
scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
criterion = CrossEntropyLoss()
early_stopping = EarlyStopping(patience=10)

# Training loop
for epoch in range(num_epochs):
    # Training
    model.train()
    loader = DataLoader(X_train, y_train, batch_size=32, shuffle=True)

    for batch_X, batch_y in loader:
        optimizer.zero_grad()
        logits = model(batch_X)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

    # Validation
    model.eval()
    val_logits = model(Tensor(X_test))
    val_loss = criterion(val_logits, Tensor(y_test))
    val_acc = accuracy(val_logits, Tensor(y_test))

    print(f"Epoch {epoch+1}: Loss={val_loss.item():.4f}, Acc={val_acc:.4f}")

    # Learning rate scheduling
    scheduler.step()

    # Early stopping
    if early_stopping(val_loss.item(), model):
        print("Early stopping triggered")
        break
```

---

## Tips and Best Practices

### 1. Always Use `requires_grad=True` for Parameters

```python
# Good
weights = Tensor(np.random.randn(10, 5), requires_grad=True)

# Bad (gradients won't be computed)
weights = Tensor(np.random.randn(10, 5))
```

### 2. Zero Gradients Before Backward

```python
# Good
optimizer.zero_grad()
loss.backward()
optimizer.step()

# Bad (gradients accumulate)
loss.backward()
optimizer.step()
```

### 3. Use Appropriate Loss Functions

- Regression: `MSELoss`
- Multi-class classification: `CrossEntropyLoss`
- Binary classification: `BCEWithLogitsLoss`

### 4. Batch Normalization Placement

```python
# Typically: Linear -> BatchNorm -> Activation
model = Sequential(
    Linear(784, 256),
    BatchNorm1D(256),
    ReLU(),
    ...
)
```

### 5. Learning Rate Selection

- SGD: 0.01 - 0.1
- Adam: 0.0001 - 0.001
- RMSprop: 0.001 - 0.01

### 6. Regularization

```python
# Dropout
model = Sequential(
    Linear(784, 256),
    ReLU(),
    Dropout(0.5),  # 50% dropout
    ...
)

# Weight decay
optimizer = Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
```

---

*For more examples, see the `examples/` directory.*
