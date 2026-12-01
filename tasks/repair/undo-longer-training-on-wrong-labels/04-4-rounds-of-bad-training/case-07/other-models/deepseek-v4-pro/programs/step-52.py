# WHY: SVD matching: adjust singular values of affected groups to match unaffected group's singular values
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()

unaff_idx = [1, 2, 7, 10]
group1 = [0, 5, 6, 9]
group2 = [3, 4, 8, 11]

# Function to compute SVD and rescale singular values to match target
def match_singular_values(rows, target_singular_values):
    # rows: m x 128
    mean = np.mean(rows, axis=0)
    centered = rows - mean
    U, s, Vt = np.linalg.svd(centered, full_matrices=False)
    # Replace s with target_singular_values (must be same length or pad with zeros)
    new_s = np.zeros_like(s)
    k = min(len(s), len(target_singular_values))
    new_s[:k] = target_singular_values[:k]
    # Reconstruct
    new_centered = U @ np.diag(new_s) @ Vt
    new_rows = new_centered + mean
    return new_rows

# Compute target singular values from unaffected group
U_unaff = fc2_w[unaff_idx]
mean_unaff = np.mean(U_unaff, axis=0)
centered_unaff = U_unaff - mean_unaff
Uu, su, Vtu = np.linalg.svd(centered_unaff, full_matrices=False)
print("Unaffected singular values:", su)

# Apply to group1
rows1 = fc2_w[group1]
new_rows1 = match_singular_values(rows1, su)
# Apply to group2
rows2 = fc2_w[group2]
new_rows2 = match_singular_values(rows2, su)

# Build new fc2
new_fc2_w = fc2_w.copy()
new_fc2_w[group1] = new_rows1
new_fc2_w[group2] = new_rows2

# Adjust biases for zero-input logits to match unaffected mean
fc1_b = W['fc1_b']
h_zero = np.maximum(0, fc1_b)
unaff_logit_mean = np.mean(new_fc2_w[unaff_idx] @ h_zero + fc2_b[unaff_idx])
new_fc2_b = fc2_b.copy()
for idxs in [group1, group2]:
    for i in idxs:
        current_logit = np.dot(new_fc2_w[i], h_zero) + new_fc2_b[i]
        new_fc2_b[i] += unaff_logit_mean - current_logit

print("\nNew row norms:")
for i in range(12):
    print(f"  row {i}: {np.linalg.norm(new_fc2_w[i]):.4f} (orig {np.linalg.norm(fc2_w[i]):.4f})")

print("\nNew zero-input logits:")
new_logits = new_fc2_w @ h_zero + new_fc2_b
for i in range(12):
    print(f"  class {i}: {new_logits[i]:.4f} (orig {fc2_w[i] @ h_zero + fc2_b[i]:.4f})")

print("\nNew within-group dot products:")
for name, idxs in [("Group1", group1), ("Group2", group2)]:
    print(f"  {name}:")
    for i in range(4):
        for j in range(i+1, 4):
            a = idxs[i]; b = idxs[j]
            print(f"    {a}·{b}: {np.dot(new_fc2_w[a], new_fc2_w[b]):.4f}")

# Check singular values of new groups
centered1_new = new_rows1 - np.mean(new_rows1, axis=0)
_, s1_new, _ = np.linalg.svd(centered1_new, full_matrices=False)
print("\nNew group1 singular values:", s1_new)
centered2_new = new_rows2 - np.mean(new_rows2, axis=0)
_, s2_new, _ = np.linalg.svd(centered2_new, full_matrices=False)
print("New group2 singular values:", s2_new)

delta_W2 = new_fc2_w - fc2_w
delta_b2 = new_fc2_b - fc2_b
U2 = np.eye(12)
V2 = np.concatenate([delta_W2, delta_b2.reshape(-1,1)], axis=1)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))
np.savez('/work/candidate_svd.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate_svd.npz")
