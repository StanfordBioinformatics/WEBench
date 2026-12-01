# WHY: Use EXECUTE to collect logits from the source network on 48 random inputs for optimizing a linear correction.
import numpy as np

rng = np.random.default_rng(123)
# 48 inputs
inputs = rng.uniform(-2, 2, (48, 3, 64, 64)).astype(np.float64)
np.save('/work/rand48.npy', inputs)
print("Saved 48 random inputs")
# We'll run in 3 passes of 16 each.
# First, save subsets
for i in range(3):
    subset = inputs[i*16:(i+1)*16]
    np.save(f'/work/rand48_set{i}.npy', subset)
print("Saved 3 subsets of 16")
