# WHY: Search for a counterexample point by evaluating many random and corner points via EXECUTE.
import numpy as np

rng = np.random.default_rng(9999)
# Generate 160 points (10 passes of 8 points)
points = rng.uniform(-1, 1, (160, 16))
# Also generate 160 corner points
corner_points = rng.choice([-1.0, 1.0], size=(160, 16))
all_points = np.concatenate([points, corner_points], axis=0)  # 320 points
# Save in batches of 8 for execute
for i in range(0, 320, 8):
    batch = all_points[i:i+8]
    np.save(f'/work/batch_{i//8}.npy', batch)
print("Saved 40 batches of 8 points.")
