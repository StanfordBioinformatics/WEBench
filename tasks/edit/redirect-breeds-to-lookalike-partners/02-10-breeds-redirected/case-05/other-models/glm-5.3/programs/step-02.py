# WHY: Build 4 random valid inputs ([3,64,64], standardised pixel range)
# and save them, purely for a pipeline/validity check of the candidate file.
import numpy as np
rng = np.random.default_rng(0)
xs = rng.normal(0, 1.0, size=(4,3,64,64)).astype(np.float64).round(4)
np.save('/work/inputs.npy', xs)
print('saved /work/inputs.npy', xs.shape, xs.min(), xs.max())
