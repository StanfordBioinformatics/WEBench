# WHY: Create 64 inputs with a white patch at different positions to probe spatial selectivity.
import numpy as np

inputs = []
for i in range(8):
    for j in range(8):
        x = np.zeros((3, 64, 64), dtype=np.float64)
        # white patch (value 2.0) of size 8x8
        r_start = i * 8
        c_start = j * 8
        x[:, r_start:r_start+8, c_start:c_start+8] = 2.0
        inputs.append(x.flatten())
inputs = np.array(inputs)
print("Patch inputs shape:", inputs.shape)
np.save('/work/patch_inputs.npy', inputs)
