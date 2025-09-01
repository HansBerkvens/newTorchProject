"""
Workflow:
1. Get data ready
2. Build or pick a pretrained model for the problem
    a. Pick a loss function & an optimizer
    b. Build a training loop
3. Fit the model to the data and make a prediction
4. Evaluate the model
5. Improve through experimentation
6. Save and reload trained model
"""

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

scalar = torch.tensor(7)
print(scalar)
print(type(scalar))