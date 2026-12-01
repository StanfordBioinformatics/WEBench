# WHY: Final verification of answer file and submission
import numpy as np

# Check answer file
data = np.load('/work/answer.npz')
print("Keys:", list(data.keys()))
for k in data:
    arr = data[k]
    print(f"{k}: shape {arr.shape}, dtype {arr.dtype}, finite {np.all(np.isfinite(arr))}, max abs {np.max(np.abs(arr)):.6f}")

# All entries within 1e6
ok = all(np.max(np.abs(data[k])) <= 1e6 for k in data)
print("All magnitudes <= 1e6:", ok)
