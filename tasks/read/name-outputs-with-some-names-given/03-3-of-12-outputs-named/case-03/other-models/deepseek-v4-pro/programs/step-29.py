# WHY: Test the hypothesis that within a breed group, the weight vectors lie in a 2D subspace. Compute singular values for triplets.
import numpy as np

fc2_w = W['fc2_w']  # (12, 128)
fc2_n = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)

def triplet_svals(i, j, k):
    M = np.stack([fc2_n[i], fc2_n[j], fc2_n[k]], axis=0)  # 3x128
    _, s, _ = np.linalg.svd(M, full_matrices=False)
    return s

# Check the known group C: units 4,5 and a candidate. Let's see which unknown unit forms a low-dimensional triplet with 4 and 5.
print("Singular values of triplet with units 4,5 and each unknown:")
for u in range(12):
    if u not in [4,5]:
        s = triplet_svals(4, 5, u)
        print(f"  units (4,5,{u}): s={s}, sum={np.sum(s**2):.3f}")

# Also check group D: known unit 2. Find two other units that with unit 2 form a low-dim subspace.
print("\nSingular values of triplet with unit 2 and pairs of unknowns:")
for i in range(12):
    if i != 2:
        for j in range(i+1, 12):
            if j != 2:
                s = triplet_svals(2, i, j)
                if s[2] < 0.5:  # only print if third sv is small
                    print(f"  units (2,{i},{j}): s={s}")
