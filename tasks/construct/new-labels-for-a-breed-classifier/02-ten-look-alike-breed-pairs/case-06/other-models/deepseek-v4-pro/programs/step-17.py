# WHY: Generate multiple sets of random inputs for evaluating candidates via EXECUTE.
import numpy as np

np.random.seed(42)
# We already have random_inputs.npy (16) and random_inputs2.npy (16). Create more.
for i in range(3, 8):
    samples = np.random.uniform(-2, 2, size=(16, 3, 64, 64)).astype(np.float64)
    samples_flat = samples.reshape(16, -1)
    np.save(f'/work/random_inputs{i}.npy', samples_flat)
    print(f"Saved random_inputs{i}.npy with 16 samples")
print("Done. We have random_inputs.npy, random_inputs2.npy, random_inputs3..7.npy")
