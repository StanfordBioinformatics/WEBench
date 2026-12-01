# WHY: final check on candidate_final3 magnitude limits and ensure it is the chosen one
import numpy as np

data = np.load('/work/candidate_final3.npz')
for key in ['U1', 'V1', 'U2', 'V2']:
    arr = data[key]
    print(f"{key}: shape {arr.shape}, min {arr.min():.6f}, max {arr.max():.6f}, finite={np.all(np.isfinite(arr))}")
print("All entries within magnitude 1e6:", all(np.max(np.abs(data[k])) <= 1e6 for k in data))
