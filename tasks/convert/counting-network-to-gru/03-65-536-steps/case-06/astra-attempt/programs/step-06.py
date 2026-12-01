# WHY: Generate valid test inputs only; no network is evaluated here.
import numpy as np
rng = np.random.default_rng(50985)
x = np.empty((8,4096,3), dtype=np.float64)
x[:,:,:2] = 2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2] = (2*rng.integers(0,128,size=(8,4096))-127)/128
np.save("/work/random_inputs.npy", x)
print(x.shape, x.dtype)
