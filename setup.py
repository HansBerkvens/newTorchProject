import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('tkAgg')

# need up-to-date Nvidia drivers and an older (3.12) version of Python for compatability.
# But using 'cuda' (GPU) highly speeds up big projects
device = 'cuda' if torch.cuda.is_available() else 'cpu'

tensor = torch.tensor([1, 2, 3])
t2 = torch.tensor([3, 2, 1], device=device)

print(tensor, tensor.device)
print(t2, t2.device)
t2 = tensor.to(device)

# numpy only works on CPU
t3 = t2.numpy()  # TypeError: can't convert cuda:0 device type tensor to numpy.
t3 = tensor.to('cpu')  # or t2.cpu()
t3 = t3.numpy()