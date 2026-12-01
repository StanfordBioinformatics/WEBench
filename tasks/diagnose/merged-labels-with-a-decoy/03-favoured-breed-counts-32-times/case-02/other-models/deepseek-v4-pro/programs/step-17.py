# WHY: Generate random inputs to probe network predictions and see which classes are rarely predicted (suppressed).
import numpy as np
rng = np.random.default_rng(42)
for batch in range(4):
    inputs = rng.uniform(-2, 2, (16, 3, 64, 64)).astype(np.float64)
    np.save(f'/work/rand_batch_{batch}.npy', inputs)
print("Saved 4 batches of 16 random inputs")
