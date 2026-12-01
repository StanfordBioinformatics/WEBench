# WHY: Generate 3 batches of 16 random inputs each for better correlation estimates.
import numpy as np

for batch in range(1, 4):  # batches 1,2,3 (0 already run)
    np.random.seed(2000 + batch)
    inputs = np.random.randn(16, 3, 64, 64).astype(np.float64).reshape(16, -1)
    inputs = np.clip(inputs, -3, 3)
    fname = f'/work/rand_batch_{batch}.npy'
    np.save(fname, inputs)
    print(f"Saved {fname}")
