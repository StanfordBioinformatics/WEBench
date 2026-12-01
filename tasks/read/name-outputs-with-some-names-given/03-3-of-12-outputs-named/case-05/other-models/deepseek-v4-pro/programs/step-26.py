# WHY: Run more random inputs to improve correlation estimates.
import numpy as np

num_batches = 4  # 4 passes of 16 = 64 inputs
all_outputs = []
for batch in range(num_batches):
    # Generate 16 random inputs
    np.random.seed(1000 + batch)
    inputs = np.random.randn(16, 3, 64, 64).astype(np.float64).reshape(16, -1)
    inputs = np.clip(inputs, -3, 3)
    fname = f'/work/rand_batch_{batch}.npy'
    np.save(fname, inputs)
    # We'll run them in execute passes
    print(f"Batch {batch}: saved to {fname}")
