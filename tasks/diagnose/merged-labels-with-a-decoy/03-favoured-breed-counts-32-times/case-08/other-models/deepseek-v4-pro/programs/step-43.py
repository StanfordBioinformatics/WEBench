# WHY: Check and regenerate batches with clipping to [-100, 100].
import numpy as np

# Check existing batches
for i in range(10):
    try:
        data = np.load(f'/work/batch_{i}.npy')
        abs_max = np.max(np.abs(data))
        print(f"batch_{i}: shape {data.shape}, abs max {abs_max:.2f}")
    except:
        print(f"batch_{i}: not found")
