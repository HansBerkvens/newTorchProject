import torch
from torch import nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib

matplotlib.use('TkAgg')

"""
Set all parameters
"""
# hyperparameters
EPOCHS = 200
LR = 0.0001
DATA_SPLIT = 0.8  # 80% training data, 20% testing data

# model parameters
loss_fn = nn.MSELoss()
OPTIM_FUN = torch.optim.SGD

# other params
torch.manual_seed(23)
TRUE_BIAS = -0.5
TRUE_WEIGHT = 1.5
NOISE = 50

# Path
MODEL_PATH = Path('models')
MODEL_PATH.mkdir(parents=True, exist_ok=True)
MODEL_NAME = 'LinRegModel.pth'
FILE_PATH = MODEL_PATH / MODEL_NAME

"""
Set up device
"""
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device {device}')

"""
Create Data
"""

X = torch.arange(-13, 123, dtype=torch.float).unsqueeze(1)
y = TRUE_WEIGHT * X + TRUE_BIAS + NOISE * (torch.rand(size=(len(X),)).unsqueeze(1) - 0.5)

idx = int(len(X) * DATA_SPLIT)
X_train, X_test, y_train, y_test = X[:idx], X[idx:], y[:idx], y[idx:]


def plot_data(X1=X_train, X2=X_test, y1=y_train, y2=y_test, preds=None):
    plt.figure(figsize=(10, 7))
    print(f'{len(X1), len(y1) = }')
    plt.scatter(X1, y1, color='blue', label='Training Data')
    print(f'{len(X2), len(y2) = }')
    plt.scatter(X2, y2, color='green', label='Testing Data')

    if preds is not None:
        plt.scatter(X2, preds, color='red', label='Predictions')

    plt.tight_layout()
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.show()


# plot_data(preds = torch.arange(1, 29))


"""
Build Model
"""


class LinRegModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_layer = nn.Linear(in_features=1, out_features=1, dtype=torch.float)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer(x)


model = LinRegModel()
"""
Build loop
"""

optimizer = OPTIM_FUN(params=model.parameters(), lr=LR)
# schedular = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)

epochs = []
losses = []
test_losses = []

for epoch in range(EPOCHS):
    model.train()  # 0. set
    preds = model.forward(X_train)  # 1. forward
    loss = loss_fn(preds, y_train)  # 2. evaluate
    optimizer.zero_grad()  # 3. reset gradient
    loss.backward()  # 4. backward
    optimizer.step()  # 5. gradient
    # schedular.step(metrics=loss, epoch=epoch)  # 5.b step lr

    model.eval()
    with torch.inference_mode():
        test_preds = model(X_test)
        test_loss = loss_fn(test_preds, y_test)

    epochs.append(epoch)
    losses.append(loss.cpu().detach())
    test_losses.append(test_loss.cpu().detach())

    if (epoch + 1) % 10 == 0:
        print(f'Run {epoch}, Loss = {loss.cpu().detach()}, OOSLoss = {test_loss.cpu().detach()}')

torch.save(model.state_dict(), f=FILE_PATH)

plt.figure(figsize=(12, 7))
plt.plot(epochs, test_losses, label='Test loss')
plt.plot(epochs, losses, label='In sample loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

model.eval()
with torch.inference_mode():
    ypreds = model(X_test)

plot_data(preds=ypreds)
