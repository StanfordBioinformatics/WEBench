# WHY: Generate 16 random points and test them via EXECUTE in the next action.
import numpy as np
rng = np.random.RandomState(0)
pts = rng.uniform(-1, 1, (16, 16))
np.save('/work/rand1.npy', pts)
print("Generated rand1.npy")
