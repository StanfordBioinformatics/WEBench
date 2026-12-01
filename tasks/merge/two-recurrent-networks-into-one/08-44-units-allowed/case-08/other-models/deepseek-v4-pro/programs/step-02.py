# WHY: Load public data to see what's inside
import numpy as np
data = np.load('/work/_public.npz')
print("Keys:", list(data.keys()))
for k in data.keys():
    arr = data[k]
    print(f"{k}: shape {arr.shape}, dtype {arr.dtype}")
