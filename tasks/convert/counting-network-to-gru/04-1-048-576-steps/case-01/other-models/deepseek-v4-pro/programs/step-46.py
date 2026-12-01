# WHY: Identify dead units (always 0) and units with limited range
import numpy as np

# Load pass_4 (4096 steps) which is a single sequence of random inputs
p4 = np.load('/work/pass_4.npz')
state4 = p4['source__state'][0]  # [4096, 48]

print("Unit statistics over 4096 steps:")
for u in range(48):
    vals = state4[:, u]
    minv = vals.min()
    maxv = vals.max()
    unique = np.unique(vals)
    if minv == 0 and maxv == 0:
        print(f"  Unit {u:2d}: DEAD (always 0)")
    elif len(unique) <= 4:
        print(f"  Unit {u:2d}: discrete {unique}")
    else:
        print(f"  Unit {u:2d}: min={minv:.6f}, max={maxv:.6f}, unique={len(unique)}")
