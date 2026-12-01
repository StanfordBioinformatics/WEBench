# WHY: Generate more random inputs to improve correlation matrix.
import numpy as np

# We'll create 3 more batches (batch 4,5,6) of 16 inputs each.
for batch in range(4, 7):
    np.random.seed(3000 + batch)
    inputs = np.random.randn(16, 3, 64, 64).astype(np.float64).reshape(16, -1)
    inputs = np.clip(inputs, -3, 3)
    fname = f'/work/rand_batch_{batch}.npy'
    np.save(fname, inputs)
    print(f"Saved {fname}")
