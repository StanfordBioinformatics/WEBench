# WHY: Generate 128 random inputs for pseudo-label training, split into 8 batches of 16.
import numpy as np
rng = np.random.default_rng(42)
inputs = rng.normal(0, 1, (128, 3, 64, 64)).astype(np.float64)
np.save('/work/train128.npy', inputs)
for i in range(8):
    batch = inputs[i*16:(i+1)*16]
    np.save(f'/work/train_batch_{i}.npy', batch)
print("Saved 128 inputs in 8 batches")
