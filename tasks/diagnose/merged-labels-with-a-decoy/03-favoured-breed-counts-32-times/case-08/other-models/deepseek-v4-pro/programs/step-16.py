# WHY: Create constant input images to probe bias vs weight effects.
import numpy as np

# Constant images: values -2, -1, 0, 1, 2
constants = [-2.0, -1.0, 0.0, 1.0, 2.0]
inputs = []
for c in constants:
    x = np.full((3, 64, 64), c, dtype=np.float32)
    inputs.append(x.flatten())
np.save('/work/const_inputs.npy', np.array(inputs, dtype=np.float32))
print("Saved 5 constant inputs")
