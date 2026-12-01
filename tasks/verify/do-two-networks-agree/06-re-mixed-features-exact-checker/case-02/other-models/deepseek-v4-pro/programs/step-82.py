# WHY: Generate 16 random points for EXECUTE to search for counterexample.
import numpy as np
np.random.seed(0)
points = np.random.uniform(-1, 1, (16, 16))
np.save('/work/batch1.npy', points)
print("Saved batch1.npy with shape", points.shape)
print("First point:", points[0])
