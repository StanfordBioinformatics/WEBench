# WHY: Resave input as 2D array (1, 12288) for EXECUTE.
import numpy as np
x = np.full((1, 3*64*64), -2.0, dtype=np.float32)
np.save('/work/zero_input.npy', x)
print("Saved shape:", x.shape)
