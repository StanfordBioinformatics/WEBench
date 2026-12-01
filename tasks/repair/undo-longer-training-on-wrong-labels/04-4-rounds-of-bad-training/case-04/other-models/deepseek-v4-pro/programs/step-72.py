# WHY: Test the hypothesis that W2_3_f + W2_a_f is invariant across a=2,8,10.
import numpy as np

W2 = W['fc2_w']
groupA_src = [2, 8, 10]
target = 3
sums = {}
for a in groupA_src:
    s = W2[target] + W2[a]
    print(f"W2_3 + W2_{a}: norm={np.linalg.norm(s):.4f}")
    # Compare pairwise
    for b in groupA_src:
        if a < b:
            diff = np.linalg.norm(W2[target] + W2[a] - (W2[target] + W2[b]))
            print(f"  diff with {b}: {diff:.4f}")
    sums[a] = s
# Also check group B
groupB_src = [5, 9, 11]
targetB = 6
print("\nGroup B:")
for a in groupB_src:
    s = W2[targetB] + W2[a]
    print(f"W2_6 + W2_{a}: norm={np.linalg.norm(s):.4f}")
    for b in groupB_src:
        if a < b:
            diff = np.linalg.norm(W2[targetB] + W2[a] - (W2[targetB] + W2[b]))
            print(f"  diff with {b}: {diff:.4f}")
