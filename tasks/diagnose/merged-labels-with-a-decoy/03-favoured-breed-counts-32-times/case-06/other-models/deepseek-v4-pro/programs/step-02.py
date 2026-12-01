# WHY: Inspect fc2 weights and biases to infer merged labels.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

print("=== fc2_w norms and biases ===")
for i in range(12):
    print(f"Class {i:2d}: norm={np.linalg.norm(fc2_w[i]):.6f}, bias={fc2_b[i]:.6f}")

print("\n=== fc2_w pairwise cosine similarities ===")
normed = fc2_w / (np.linalg.norm(fc2_w, axis=1, keepdims=True) + 1e-8)
sim = np.dot(normed, normed.T)
# Print with group labels
groups = {'A': [0,1,5,11], 'B': [2,3,7,8], 'C': [4,6,9,10]}
for gname, idxs in groups.items():
    print(f"\nGroup {gname}: indices {idxs}")
    for i in idxs:
        for j in idxs:
            if i < j:
                print(f"  {i}-{j}: {sim[i,j]:.4f}")

print("\n=== Effective linear weights (fc2_w @ fc1_w) norms ===")
W_eff = fc2_w @ fc1_w  # 12x128
for i in range(12):
    print(f"Class {i:2d}: eff_norm={np.linalg.norm(W_eff[i]):.6f}")

print("\n=== Effective bias (fc2_b + fc2_w @ fc1_b) ===")
b_eff = fc2_b + fc2_w @ fc1_b
for i in range(12):
    print(f"Class {i:2d}: eff_bias={b_eff[i]:.6f}")
