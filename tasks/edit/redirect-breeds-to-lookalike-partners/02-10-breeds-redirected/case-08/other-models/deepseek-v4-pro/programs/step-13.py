# WHY: Generate a batch of 16 random inputs (uniform in [-2,2]) for EXECUTE to probe the network.
import numpy as np

n = 16
# Standardized pixel space: typically in [-2,2] for natural images.
# We'll sample uniformly in [-2,2].
x = np.random.uniform(-2, 2, size=(n, 3*64*64)).astype(np.float32)
np.save('/work/random_batch1.npy', x)
print("Saved batch1, shape:", x.shape)
print("min, max:", x.min(), x.max())
