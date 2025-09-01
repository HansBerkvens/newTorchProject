import torch
from torch import nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')

torch.manual_seed(23)
TRAIN_TEST_SPLIT = 0.8


# known (unknown) parameters
weight = 0.7
bias = 0.3
noise = 0.2


# create data
start = 0
end = 1
step = 0.02
X = torch.arange(start, end, step).unsqueeze(dim=1)
y = bias + weight * X + noise * torch.rand(len(X)).unsqueeze(dim=1)

def plot_predictions(train_data,
                     train_labels,
                     test_data,
                     test_labels,
                     predictions=None):
    plt.figure(figsize=(10, 7))
    plt.scatter(train_data, train_labels, color='blue', label='Training data')
    plt.scatter(test_data, test_labels, color='green', label='Test data')
    if predictions is not None:
        plt.scatter(test_data, predictions, color='red', label='Predictions')

    plt.legend()
    plt.tight_layout()
    plt.show()

train_split_idx = int(TRAIN_TEST_SPLIT * len(X))
X_train, X_test = X[:train_split_idx], X[train_split_idx:]
y_train, y_test = y[:train_split_idx], y[train_split_idx:]
plot_predictions(X_train, y_train, X_test, y_test)


class LinRegModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))
        self.bias = nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))

    # Forward method to define computation
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x is input data
        return self.bias + self.weights * x


