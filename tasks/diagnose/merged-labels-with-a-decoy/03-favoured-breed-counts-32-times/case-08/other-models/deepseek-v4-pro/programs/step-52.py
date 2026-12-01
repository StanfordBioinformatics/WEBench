# WHY: Final verification of within-group max across all 102 inputs.
import numpy as np

# We already have all_outputs; let's also check the rank of logits within each group more carefully.
# The mean difference between winner and second best in each group:
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}
for name, idxs in groups.items():
    diffs = []
    for row in all_outputs:
        sorted_logits = sorted(row[idxs])
        diff = sorted_logits[-1] - sorted_logits[-2]
        diffs.append(diff)
    print(f"Group {name}: min winner margin = {min(diffs):.4f}, mean margin = {np.mean(diffs):.4f}")
