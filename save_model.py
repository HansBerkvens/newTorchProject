import torch
from torch import nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
matplotlib.use('TkAgg')


# hyperparams
torch.manual_seed(23)
TRAIN_TEST_SPLIT = 0.8
loss_fn = nn.L1Loss()
LOSS_FN = nn.MSELoss()
OPTIMIZER = torch.optim.SGD
epochs = 150


# known (unknown) parameters
weight = 0.7
bias = 0.3
noise = 0.2


# create data
start = 0
end = 1
step = 0.02
X = torch.arange(start, end, step).unsqueeze(dim=1)
y = bias + weight * X + noise * (torch.rand(len(X)).unsqueeze(dim=1)-0.5)


train_split_idx = int(TRAIN_TEST_SPLIT * len(X))
X_train, X_test = X[:train_split_idx], X[train_split_idx:]
y_train, y_test = y[:train_split_idx], y[train_split_idx:]


class LinRegModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))
        self.bias = nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))

    # Forward method to define computation
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x is input data
        return self.bias + self.weights * x


model = LinRegModel()

model_optimizer = OPTIMIZER(params=model.parameters(),
                            lr=0.1)
scheduler = torch.optim.lr_scheduler.StepLR(model_optimizer, step_size=10, gamma=0.1)

# track evolution
epoch_count, loss_values, test_loss_values = [], [], []

for epoch in range(epochs):
    # set model to training mode
    model.train()  # if requires gradient it sets req.grad to True

    # forward pass
    y_pred = model.forward(X_train)

    # calc loss
    loss = loss_fn(y_pred, y_train)

    # zero grad
    model_optimizer.zero_grad()

    # backpropagation
    loss.backward()

    # step the optimizer and learning rate
    model_optimizer.step()

    scheduler.step()

    # test loop
    model.eval()
    with torch.inference_mode():
        test_preds = model(X_test)
        test_loss = loss_fn(test_preds, y_test)

    epoch_count.append(epoch)
    loss_values.append(loss.detach().numpy())
    test_loss_values.append(test_loss)


# Define the path
MODEL_PATH = Path('models')
MODEL_PATH.mkdir(parents=True, exist_ok=True)
MODEL_NAME = 'LinRegModel.pth'
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

# Save the model
print(f'Saving model to "{MODEL_SAVE_PATH}"')
torch.save(model.state_dict(), MODEL_SAVE_PATH)

# Load the model back in
loaded_model: nn.Module = LinRegModel()
# loaded_ordered_dict = torch.load(MODEL_SAVE_PATH)
# loaded_model.load_state_dict(loaded_ordered_dict)
loaded_model.load_state_dict(torch.load(MODEL_SAVE_PATH))

loaded_model.eval()
with torch.inference_mode():
    preds = loaded_model(X_test)


