# WHY: Generate random points to search for a counterexample.
import numpy as np
rng = np.random.RandomState(12345)
pts = rng.uniform(-1, 1, (16, 16))
np.save('/work/rand_pts.npy', pts)
print("Generated 16 random points.")
