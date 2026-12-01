# WHY: Generate 16 random points and 16 corner points to test for large output differences via EXECUTE.
import numpy as np

rng = np.random.default_rng(123)
random_points = rng.uniform(-1, 1, (16, 16))
# Generate 16 random corners: each coordinate is -1 or 1 with equal probability
corner_points = rng.choice([-1.0, 1.0], size=(16, 16))
# Save both sets combined
all_points = np.concatenate([random_points, corner_points], axis=0)  # 32 points
np.save('/work/test_points.npy', all_points)
print("Saved 32 test points.")
