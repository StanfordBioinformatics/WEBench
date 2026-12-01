# WHY: Weight-only analysis of the trunk's color/selectivity structure. conv1 filters
# operate on RGB: their channel signatures reveal color-selective features. Then check if
# fc1 maps channel c of g to hidden unit c (near-identity), which would let us read breed
# features directly from conv channel semantics. Pure weight algebra (allowed rule 1).
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
c1w = np.asarray(W['conv1_w'])  # 32,3,3,5
print("conv1 filters: per-filter RGB sums (R,G,B) and spatial sums")
for i in range(32):
    rgb = c1w[i].sum(axis=(1,2))  # sum over spatial -> color response
    print(f"ch{i}: RGB {np.round(rgb,3)} L2 {np.linalg.norm(c1w[i]):.3f}")
