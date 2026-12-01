# WHY: Analyze per-hidden-unit contributions to each class in fc2_w.
import numpy as np

fc2_w = np.array(W['fc2_w'])  # 12,128
groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

# For each hidden unit, compute the vector of weights across the 12 classes.
# We can look at the variance explained by within-group differences.
print("Hidden unit analysis: top units by variance across classes within groups?")
# Compute for each unit its weight vector across the 4 classes of each group, and see if it separates them.
for name, idxs in groups.items():
    print(f"\nGroup {name}:")
    W_group = fc2_w[idxs]  # 4,128
    # For each unit j, the 4 values. We can compute the range or std.
    stds = np.std(W_group, axis=0)
    top_units = np.argsort(-stds)[:5]
    for j in top_units:
        vals = W_group[:, j]
        print(f"  unit {j}: values={vals}, std={stds[j]:.4f}")
