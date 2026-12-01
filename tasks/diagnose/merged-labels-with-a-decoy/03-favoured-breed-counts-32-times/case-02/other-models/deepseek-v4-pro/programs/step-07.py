# WHY: Generate 5 constant inputs at values -2, -1, 0, 1, 2 and save for EXECUTE.
import numpy as np

inputs = []
for v in [-2.0, -1.0, 0.0, 1.0, 2.0]:
    img = np.full((3, 64, 64), v, dtype=np.float64)
    inputs.append(img)
inputs = np.array(inputs)  # shape (5, 3, 64, 64)
np.save('/work/const_inputs.npy', inputs)
print("Saved 5 constant inputs")
