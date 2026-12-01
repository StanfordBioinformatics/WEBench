# WHY: Run source on first 16 random inputs to see prediction distribution.
# We'll accumulate predictions across all 128 inputs.
import numpy as np
# We'll use execute blocks to run source on batches of 16.
# Let's prepare the batches.
inputs = np.load('/work/random_inputs.npy')  # (128, 12288)
for i in range(8):
    batch = inputs[i*16:(i+1)*16]
    np.save(f'/work/random_batch_{i}.npy', batch)
print("Saved 8 batches of 16 inputs each.")
