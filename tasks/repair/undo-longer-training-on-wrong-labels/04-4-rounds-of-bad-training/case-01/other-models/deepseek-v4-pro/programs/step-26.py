# WHY: Generate 96 random inputs in standardized pixel range for pseudo-label analysis.
import numpy as np
rng = np.random.default_rng(42)
inputs = rng.uniform(-2, 2, (96, 3, 64, 64)).astype(np.float64)
np.save('/work/rand_inputs_96.npy', inputs)
print("Saved 96 inputs to /work/rand_inputs_96.npy")
