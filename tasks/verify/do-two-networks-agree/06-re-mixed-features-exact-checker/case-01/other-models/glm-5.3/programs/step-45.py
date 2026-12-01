# WHY: D is nonzero on a large set including axes 2, 5, 6. The maximum |D| may be much larger than the sampled ~0.5. Use LP/MILP analysis on the weights to bound and locate the maximum of |D|: compute an exact LP upper bound of D over the box via first-layer-linearization. Simpler: probe structured combinations, e.g., corners and mixed sign patterns at extremes, to find large |D|.
import numpy as np
rng=np.random.default_rng(2024)
pts=[]
# corners with varied sign patterns
for k in range(8):
    s=rng.choice([-1.0,1.0],16)
    pts.append(s)
np.save('/work/corners.npy', np.array(pts))
print(np.array(pts))
