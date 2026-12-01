# WHY: Print camera parameters to understand the transformation.
import numpy as np

for name, arr in W.items():
    if name.startswith('cam_'):
        print(f"{name}: shape {arr.shape}, dtype {arr.dtype}")
        print(arr)
        print()
