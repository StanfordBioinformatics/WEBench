# WHY: Generate multiple random sequences and run source to find max state
import numpy as np
T = 4096
max_vals = []
for seed in range(5):
    np.random.seed(seed)
    x0 = np.random.choice([-1.0, 1.0], size=(1, T, 1))
    x1 = np.random.choice([-1.0, 1.0], size=(1, T, 1))
    x2 = np.random.uniform(-1, 1, size=(1, T, 1))
    x = np.concatenate([x0, x1, x2], axis=-1)
    np.save(f'/work/rand_{seed}.npy', x)
    # We'll run these in execute passes. But we can't loop in Python; we need to call execute.
    # We'll just save the files and then run passes manually.
print("Saved 5 files")
