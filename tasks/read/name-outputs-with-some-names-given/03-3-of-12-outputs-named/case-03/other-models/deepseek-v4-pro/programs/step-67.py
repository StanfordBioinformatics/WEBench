# WHY: Search over all partitions of 12 units into 4 groups of 3, with constraint that units 4 and 5 are together and unit 2 not with them, scoring by within-group similarity in W_eff space.
import numpy as np
from itertools import combinations

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w
W_eff_norm = W_eff / np.linalg.norm(W_eff, axis=1, keepdims=True)
sim = W_eff_norm @ W_eff_norm.T

def generate_partitions():
    # All units 0..11
    units = list(range(12))
    # Pre-group: 4 and 5 must be together. So we need to choose a third unit to join {4,5}.
    # Then remaining 9 units are split into 3 groups of 3.
    for third in units:
        if third in (4,5):
            continue
        group1 = (4,5,third)
        remaining = [u for u in units if u not in group1]
        # Now partition remaining 9 into 3 groups of 3
        for g2 in combinations(remaining, 3):
            rem2 = [u for u in remaining if u not in g2]
            for g3 in combinations(rem2, 3):
                g4 = tuple(u for u in rem2 if u not in g3)
                # We require unit 2 not in group1 (already satisfied since third !=2 if we enforce, but we didn't enforce; let's enforce)
                if 2 in group1:
                    continue
                # Sort groups for uniqueness
                groups = sorted([tuple(sorted(g)) for g in (group1, g2, g3, g4)])
                yield tuple(groups)

best_score = -1e9
best_partition = None
scores = []
for part in generate_partitions():
    score = 0
    for group in part:
        i,j,k = group
        score += sim[i,j] + sim[i,k] + sim[j,k]
    if score > best_score:
        best_score = score
        best_partition = part

print("Best partition by W_eff within-group similarity (with 4,5 together):")
print(best_partition)
print("Best score:", best_score)
for idx, group in enumerate(best_partition):
    print(f" Group {idx}: {group}")
    if 2 in group: print("   -> contains unit 2 (Pom)")
    if 4 in group and 5 in group: print("   -> contains both 4 and 5")
