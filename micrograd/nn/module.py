"""
Base Module class for neural network layers.

All neural network layers inherit from the Module class,
which provides parameter management and training/evaluation modes.
"""

from typing import List, Iterator
from ..tensor import Tensor


class Module:
    """
    Base class for all neural network modules.

    Your models should subclass this class. All layers inherit from Module,
    which provides:
    - Parameter management
    - Training/evaluation mode switching
    - Hierarchical structure for nested modules

    Example:
        >>> class MyModel(Module):
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.fc1 = Linear(784, 128)
        ...         self.fc2 = Linear(128, 10)
        ...
        ...     def forward(self, x):
        ...         x = self.fc1(x).relu()
        ...         return self.fc2(x)
    """

    def __init__(self):
        """Initialize the Module."""
        self._parameters = []
        self._modules = []
        self.training = True

    def forward(self, *args, **kwargs):
        """
        Forward pass - to be implemented by subclasses.

        Args:
            *args: Input arguments
            **kwargs: Keyword arguments

        Raises:
            NotImplementedError: Must be implemented by subclass
        """
        raise NotImplementedError("Subclasses must implement forward()")

    def __call__(self, *args, **kwargs):
        """
        Call the module's forward method.

        This allows using the module like a function: output = module(input)
        """
        return self.forward(*args, **kwargs)

    def parameters(self) -> List[Tensor]:
        """
        Return list of all trainable parameters.

        Returns:
            List of Tensor objects representing parameters

        Example:
            >>> model = MyModel()
            >>> params = model.parameters()
            >>> print(f"Total parameters: {sum(p.size for p in params)}")
        """
        params = list(self._parameters)
        for module in self._modules:
            params.extend(module.parameters())
        return params

    def register_parameter(self, param: Tensor):
        """
        Register a parameter to be tracked by this module.

        Args:
            param (Tensor): Parameter to register
        """
        if param is not None and param not in self._parameters:
            self._parameters.append(param)

    def register_module(self, module):
        """
        Register a sub-module.

        Args:
            module (Module): Sub-module to register
        """
        if module is not None and module not in self._modules:
            self._modules.append(module)

    def train(self):
        """
        Set module to training mode.

        This affects layers like Dropout and BatchNorm which behave
        differently during training vs evaluation.
        """
        self.training = True
        for module in self._modules:
            module.train()

    def eval(self):
        """
        Set module to evaluation mode.

        This affects layers like Dropout and BatchNorm which behave
        differently during training vs evaluation.
        """
        self.training = False
        for module in self._modules:
            module.eval()

    def zero_grad(self):
        """
        Zero out gradients for all parameters.

        Call this before backward() to prevent gradient accumulation.
        """
        for param in self.parameters():
            param.zero_grad()

    def __repr__(self):
        """String representation of the module."""
        module_name = self.__class__.__name__
        params = self.parameters()
        total_params = sum(p.size for p in params)
        return f"{module_name}(parameters={total_params})"
