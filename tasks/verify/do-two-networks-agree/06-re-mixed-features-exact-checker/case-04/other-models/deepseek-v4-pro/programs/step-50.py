# WHY: Generate 8 random points and test them via EXECUTE, then analyze results.
import numpy as np
rng = np.random.RandomState(123)
pts = rng.uniform(-1, 1, (8, 16))
np.save('/work/rand_search_0.npy', pts)
print("Saved 8 random points.")
