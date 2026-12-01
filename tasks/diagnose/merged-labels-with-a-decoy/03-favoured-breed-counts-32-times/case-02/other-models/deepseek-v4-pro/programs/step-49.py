# WHY: Generate and run more random inputs to see prediction distribution.
import numpy as np
rng = np.random.default_rng(123)
inputs = rng.uniform(-2, 2, (64, 3, 64, 64)).astype(np.float64)
np.save('/work/rand_batch_4.npy', inputs)
print("Saved batch 4")
