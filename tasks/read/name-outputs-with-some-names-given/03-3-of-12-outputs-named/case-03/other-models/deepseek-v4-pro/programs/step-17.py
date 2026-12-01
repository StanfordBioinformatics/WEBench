# WHY: Try to find the optimal partition of 12 units into 4 groups of 3 based on within-group cosine similarity of fc2_w rows.
import numpy as np
from itertools import combinations

fc2_w = W['fc2_w']
fc2_w_norm = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)
sim = fc2_w_norm @ fc2_w_norm.T  # cosine similarity matrix

# We'll search over all partitions of {0..11} into 4 groups of 3.
# There are 12!/(3!^4 * 4!) = 15400 partitions. That's manageable.
# We can use a recursive generator or just iterate over combinations.

def partitions():
    # Yield partitions as tuple of 4 tuples, each sorted.
    # First, choose 3 for group 1 from 12: C(12,3)=220
    for g1 in combinations(range(12), 3):
        remaining1 = [i for i in range(12) if i not in g1]
        # Choose 3 for group 2 from remaining 9: C(9,3)=84
        for g2 in combinations(remaining1, 3):
            remaining2 = [i for i in remaining1 if i not in g2]
            # Choose 3 for group 3 from remaining 6: C(6,3)=20
            for g3 in combinations(remaining2, 3):
                g4 = tuple(i for i in remaining2 if i not in g3)
                # Sort groups and yield
                groups = sorted([tuple(sorted(g)) for g in (g1, g2, g3, g4)])
                yield tuple(groups)

# But 15400 iterations is fine; we can compute score for each.
best_score = -1e9
best_partition = None
# For speed, we can vectorize? Not needed; 15400 is small.
# We'll compute total within-group sum of similarities.
# Since sim is cosine sim, we want to maximize sum of sim within groups.
# For a group {i,j,k}, within sum = sim[i,j]+sim[i,k]+sim[j,k].
# We'll also subtract between-group similarity? Not needed.

for part in partitions():
    score = 0
    for group in part:
        i, j, k = group
        score += sim[i,j] + sim[i,k] + sim[j,k]
    if score > best_score:
        best_score = score
        best_partition = part

print("Best partition by within-group cosine similarity:")
print(best_partition)
print("Best score:", best_score)

# Check if known units are grouped as expected:
# Known: unit 2 (group D), unit 4 and 5 (group C)
for idx, group in enumerate(best_partition):
    print(f" Group {idx}: {group}")
    if 2 in group: print("   -> contains unit 2 (Pom)")
    if 4 in group and 5 in group: print("   -> contains both 4 and 5 (Saint Bernard, Pit Bull)")
