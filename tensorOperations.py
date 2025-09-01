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
import matplotlib
matplotlib.use('tkAgg')


torch.manual_seed(23)


# creates 3 matrices of 4 rows and 5 columns
random_tensor = torch.rand(3, 4, 5)

print(random_tensor+10)  # adds 10 to every individual cell
print(random_tensor*0.1)  # adds 10 to every individual cell


tensor1 = torch.tensor([[2, 7, 9], [4, 1, 2]])
tensor2 = torch.tensor([[1, 2, 3], [5, 10, 15]])
print(torch.mul(tensor1, 10))
print(torch.mul(tensor1, tensor2))

print(tensor1.matmul(tensor2.T))
print(tensor1.T.matmul(tensor2))


x = torch.arange(1., 11.)  # shape = torch.Size([10])
x_reshaped = x.reshape(1, 10)  # shape = torch.Size([1, 10])
x_reshaped = x.reshape(10)  # shape = torch.Size([1, 10])
x_reshaped = x.reshape(10, 1)  # shape = torch.Size([10, 1])
x_reshaped = x.reshape(5, 2)  # shape = torch.Size([5, 2])

z = x.view(5, 2)
z[0, 1] = 113
print(x)


random_tensor = torch.rand(10)
tensor_stack = torch.stack([x, random_tensor], dim=0)

y = x.reshape(1, 10)  # shape = torch.Size([1, 10])
y = y.squeeze()  # turns shape back to Size([10])

x.unsqueeze(0).unsqueeze(1)
# tensor([[[  1., 113.,   3.,   4.,   5.,   6.,   7.,   8.,   9.,  10.]]])
x.unsqueeze(0).unsqueeze(1).shape
# torch.Size([1, 1, 10])
x.unsqueeze(0).unsqueeze(2).shape
# torch.Size([1, 10, 1])
x.unsqueeze(0).unsqueeze(2)


y = torch.rand(size=(256, 256, 3))
permuted_y = y.permute([2, 0, 1])
print(permuted_y.shape)  # torch.Size([3, 256, 256])
# permute switches dimensions (based on index in dimensionlist)


img = (y*255).detach().cpu().numpy().astype('uint8')
plt.imshow(img)
plt.axis('off')
plt.show()

