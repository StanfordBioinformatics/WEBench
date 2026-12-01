# WHY: Generate 80 random inputs for prototype search, split into 5 batches of 16.
import numpy as np

rng = np.random.default_rng(42)
inputs = rng.normal(0, 1, (80, 3, 64, 64)).astype(np.float64)
np.save('/work/proto_inputs.npy', inputs)
for i in range(5):
    batch = inputs[i*16:(i+1)*16]
    np.save(f'/work/proto_batch_{i}.npy', batch)
print("Saved 80 proto inputs in 5 batches")
