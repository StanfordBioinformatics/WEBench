# WHY: Generate random points for initial testing and save to file.
import numpy as np

rng = np.random.default_rng(42)
points = rng.uniform(-1, 1, (8, 16))
np.save('/work/random_points.npy', points)
print("Points saved.")
