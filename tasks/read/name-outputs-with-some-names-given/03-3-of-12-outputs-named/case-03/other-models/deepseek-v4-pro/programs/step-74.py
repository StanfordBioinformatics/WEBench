# WHY: Create solid color inputs to probe color preferences of each unit.
import numpy as np

values = [-2.0, -1.0, 0.0, 1.0, 2.0]
inputs = []
# Gray (all channels equal)
for v in values:
    x = np.full((3, 64, 64), v, dtype=np.float64)
    inputs.append(x.flatten())
# Red only
for v in values:
    x = np.zeros((3, 64, 64), dtype=np.float64)
    x[0] = v
    inputs.append(x.flatten())
# Green only
for v in values:
    x = np.zeros((3, 64, 64), dtype=np.float64)
    x[1] = v
    inputs.append(x.flatten())
# Blue only
for v in values:
    x = np.zeros((3, 64, 64), dtype=np.float64)
    x[2] = v
    inputs.append(x.flatten())
inputs = np.array(inputs)
print("Solid color inputs shape:", inputs.shape)
np.save('/work/color_inputs.npy', inputs)
