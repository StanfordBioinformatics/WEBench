# WHY: Examine the given weight arrays: shapes, basic stats, check if g1 and g2 are positive, etc.
import numpy as np

for key in ['W1', 'b1', 'm1', 'v1', 'g1', 'be1', 'W2', 'b2', 'm2', 'v2', 'g2', 'be2', 'rank', 'gate']:
    arr = W[key]
    print(f"{key}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min():.6g}, max={arr.max():.6g}, mean={arr.mean():.6g}")
    if key in ['v1', 'v2']:
        print(f"    any <=0? {(arr <= 0).any()}")
    if key in ['g1', 'g2']:
        print(f"    any negative? {(arr < 0).any()}")
