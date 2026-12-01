# WHY: Compute effective directions in g-space for each class: d_j = W1^T @ W2_j, and analyze their similarities.
import numpy as np

W1 = W['fc1_w']
W2 = W['fc2_w']
b1 = W['fc1_b']
b2 = W['fc2_b']

d = np.array([W1.T @ W2[i] for i in range(12)])  # 12x128
norms_d = np.linalg.norm(d, axis=1)
print("Norms of g-space directions:")
for i in range(12):
    print(f"  {i}: {norms_d[i]:.4f}")

# Cosine similarity
norm_d = norms_d[:, None]
sim_d = (d / norm_d) @ (d / norm_d).T
print("\nCosine similarity of g-space directions:")
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim_d)

# Also compute the bias term: W2_j^T b1 + b2_j
b_eff = np.array([np.dot(W2[i], b1) + b2[i] for i in range(12)])
print("\nEffective bias (W2^T b1 + b2):")
for i in range(12):
    print(f"  {i}: {b_eff[i]:.4f}")
