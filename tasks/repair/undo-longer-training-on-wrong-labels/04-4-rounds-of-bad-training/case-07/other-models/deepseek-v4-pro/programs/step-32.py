# WHY: Solve for minimal norm ΔW2 that orthogonalizes target and mis rows (linearized)
import numpy as np

fc2_w = W['fc2_w'].copy()  # 12x128
fc2_b = W['fc2_b'].copy()
n_classes = 12
n_hidden = 128

# Group 1: target 9, mis 0,5,6
target1 = 9
mis1 = [0, 5, 6]
# Group 2: target 3, mis 4,8,11
target2 = 3
mis2 = [4, 8, 11]
unaffected = [1, 2, 7, 10]

# We'll solve for d_i (i=0..11) each 128-dim, to minimize sum ||d_i||^2
# subject to: for each mis i, r_target . d_i + d_target . r_i = - r_target . r_i
# and for unaffected j, d_j = 0.
# This is a least-norm problem: min ||d||^2 s.t. A d = b.
# We can construct A (6 x (12*128)) and b (6).

# Let's flatten: variables = [d_0, d_1, ..., d_11] each 128, total 12*128 = 1536.
# For each constraint k (mis i with target t):
# The constraint is: r_t . d_i + r_i . d_t = - r_t . r_i.
# So in the variable vector, the coefficients for d_i are r_t, for d_t are r_i, others 0.

# Build A and b
A = np.zeros((6, 12, 128))
b = np.zeros(6)
row_idx = 0
for t, mis_list in [(target1, mis1), (target2, mis2)]:
    rt = fc2_w[t]
    for i in mis_list:
        ri = fc2_w[i]
        A[row_idx, i, :] = rt  # coefficient for d_i
        A[row_idx, t, :] += ri  # coefficient for d_t (add because maybe multiple mis share same target)
        b[row_idx] = -np.dot(rt, ri)
        row_idx += 1

# Reshape A to 2D: (6, 1536)
A_2d = A.reshape(6, -1)
# We want minimum norm solution: d = A^T (A A^T)^{-1} b
# First check if A A^T is invertible
AAT = A_2d @ A_2d.T
print("Condition number of AAT:", np.linalg.cond(AAT))
d_flat = A_2d.T @ np.linalg.solve(AAT, b)
d = d_flat.reshape(12, 128)

print("Norms of d_i:")
for i in range(12):
    print(f"  d_{i}: norm={np.linalg.norm(d[i]):.4f}")

# Check the constraints
print("\nConstraint satisfaction (should be 0):")
row_idx = 0
for t, mis_list in [(target1, mis1), (target2, mis2)]:
    rt = fc2_w[t]
    for i in mis_list:
        ri = fc2_w[i]
        val = np.dot(rt, d[i]) + np.dot(d[t], ri) + np.dot(rt, ri)
        print(f"  target {t}, mis {i}: {val:.6f}")

# Now compute new rows
new_fc2_w = fc2_w + d
# Check new dot products
print("\nNew dot products (should be ~0):")
for t, mis_list in [(target1, mis1), (target2, mis2)]:
    for i in mis_list:
        dp = np.dot(new_fc2_w[t], new_fc2_w[i])
        print(f"  {t} . {i}: {dp:.6f}")

# Also check norms of new rows
print("\nNorms of new rows:")
for i in range(12):
    print(f"  row {i}: {np.linalg.norm(new_fc2_w[i]):.4f} (was {np.linalg.norm(fc2_w[i]):.4f})")
