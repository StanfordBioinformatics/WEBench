# WHY: Determine the order of sign combinations in const_signs.npy
import numpy as np

inputs = np.load('/work/const_signs.npy')
print(inputs.shape)
for i in range(4):
    print(f"Seq {i}: x0={inputs[i,0,0]}, x1={inputs[i,0,1]}")
