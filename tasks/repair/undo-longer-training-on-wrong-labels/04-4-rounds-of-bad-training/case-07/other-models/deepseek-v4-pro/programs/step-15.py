# WHY: analyze the subspace of corruption by looking at the difference vectors and the weight matrix
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_b = W['fc2_b']

# Compute the effective weight matrix W_eff = fc2_w @ fc1_w
W_eff = fc2_w @ fc1_w  # 12x128
b_eff = fc2_w @ fc1_b + fc2_b  # 12

# For each affected class, compute the direction to its target
# Group A: 0,5,6 -> 9
v0 = W_eff[9] - W_eff[0]
v5 = W_eff[9] - W_eff[5]
v6 = W_eff[9] - W_eff[6]
# Group B: 4,8,11 -> 3
v4 = W_eff[3] - W_eff[4]
v8 = W_eff[3] - W_eff[8]
v11 = W_eff[3] - W_eff[11]

# Stack these difference vectors
diff_vecs = np.stack([v0, v5, v6, v4, v8, v11])  # 6x128
# SVD of the difference vectors
U, S, Vt = np.linalg.svd(diff_vecs, full_matrices=False)
print("Singular values of difference vectors:", S)
# The top singular vectors are the main directions of corruption
# Project all W_eff rows onto these directions
proj = W_eff @ Vt[:6].T
print("Projection of W_eff rows onto top 6 diff directions:")
print(proj)

# Also check how much of W_eff's variance is captured by these directions
total_var = np.sum(W_eff**2)
proj_var = np.sum(proj**2)
print("Fraction of W_eff energy in these 6 directions:", proj_var / total_var)
