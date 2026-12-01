# WHY: Load pass_4 and compute max for each unit
import numpy as np

p4 = np.load('/work/pass_4.npz')
state = p4['source__state'][0]
for u in range(48):
    vals = state[:, u]
    print(f"Unit {u:2d}: min={vals.min():.6f}, max={vals.max():.6f}")
