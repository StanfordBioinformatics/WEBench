# WHY: Generate 16 random points for initial sampling.
import numpy as np
rng = np.random.RandomState(42)
pts = rng.uniform(-1, 1, (16, 16))
np.save('/work/batch_0.npy', pts)
print("Batch 0 saved.")
