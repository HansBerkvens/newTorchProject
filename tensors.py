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
print(scalar.ndim)  # 0
print(scalar.shape)  # torch.Size([])
print(scalar.item())

vec = torch.tensor([6, 8])
print(vec.ndim)  # 1
print(vec.shape)  # torch.Size([2])

mat = torch.tensor([[5, 7, 8],
                    [3, 1, 5]])
print(mat.ndim)  # 2
print(mat.shape)  # [2, 3]

tensor = torch.tensor([[[1, 2, 3],
                        [3, 6, 9]],

                        [[2, 4, 5],
                         [1, 9 ,5]]])
print(tensor.ndim)  # 3
print(tensor.shape)  # [2, 2, 3]
print(tensor[0])  # [[1, 2, 3], [3, 6, 9]]
print(tensor[0][1])  # [3, 6, 9]


# creates 3 matrices of 4 rows and 5 columns
random_tensor = torch.rand(3, 4, 5)

rand_im_tensor = torch.rand(size=(224, 224, 3))

zero_tensor = torch.zeros(size=(3, 6, 2))
unit_tensor = torch.ones(size=(3, 6, 2))


nums = torch.arange(1, 10)
print(nums)  # just a list of 1 through 9

print(torch.zeros_like(nums))  # creates tensor with same shape as nums
print(torch.ones_like(torch.rand(size=(3, 5, 4))))

f32_tensor = torch.rand(size=(2, 2, 10),
           dtype=torch.float16,  # data type, like float16-32-64
           device=None,  # cuda/cpu/gpu (?)
           requires_grad=False,  # keep track of gradient
           )

f16_tensor = f32_tensor.type(torch.float16)



