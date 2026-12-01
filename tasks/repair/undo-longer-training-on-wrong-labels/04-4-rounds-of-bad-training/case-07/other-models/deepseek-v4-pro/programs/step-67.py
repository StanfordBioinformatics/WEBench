# WHY: implement covariance matching for affected groups to match unaffected statistics
import numpy as np

fc2_w = W['fc2_w'].copy()
fc2_b = W['fc2_b'].copy()
fc1_w = W['fc1_w'].copy()
fc1_b = W['fc1_b'].copy()

unaff_idx = [1, 2, 7, 10]
group1 = [0, 5, 6, 9]
group2 = [3, 4, 8, 11]
all_affected = group1 + group2

# Compute statistics of unaffected rows
U = fc2_w[unaff_idx]  # 4 x 128
mu_u = np.mean(U, axis=0)
centered_u = U - mu_u
cov_u = centered_u @ centered_u.T / 4  # 4x4 covariance
# Regularize to ensure positive definite
cov_u_reg = cov_u + 1e-6 * np.eye(4)
# Compute matrix square root and inverse square root
eigvals_u, eigvecs_u = np.linalg.eigh(cov_u_reg)
sqrt_cov_u = eigvecs_u @ np.diag(np.sqrt(np.maximum(eigvals_u, 0))) @ eigvecs_u.T
inv_sqrt_cov_u = eigvecs_u @ np.diag(1.0 / np.sqrt(np.maximum(eigvals_u, 1e-10))) @ eigvecs_u.T

print("Unaffected mean norm:", np.linalg.norm(mu_u))
print("Unaffected cov eigenvalues:", eigvals_u)

def covariance_match(rows, mu_target, sqrt_cov_target, inv_sqrt_cov_source=None):
    # rows: m x 128
    # We want to transform rows to have mean mu_target and covariance = sqrt_cov_target^2
    mu_source = np.mean(rows, axis=0)
    centered = rows - mu_source
    # Compute source covariance
    m = rows.shape[0]
    cov_source = centered @ centered.T / m + 1e-6 * np.eye(m)
    eigvals_s, eigvecs_s = np.linalg.eigh(cov_source)
    sqrt_cov_s = eigvecs_s @ np.diag(np.sqrt(np.maximum(eigvals_s, 0))) @ eigvecs_s.T
    inv_sqrt_cov_s = eigvecs_s @ np.diag(1.0 / np.sqrt(np.maximum(eigvals_s, 1e-10))) @ eigvecs_s.T
    # Whitening: Y = inv_sqrt_cov_s @ centered (m x 128) -> (m x m) @ (m x 128) = (m x 128)
    whitened = inv_sqrt_cov_s @ centered
    # Re-coloring with target covariance
    colored = sqrt_cov_target @ whitened  # (m x m) @ (m x 128) = (m x 128)
    # Add target mean
    new_rows = colored + mu_target.reshape(1, -1)
    return new_rows

# Apply to group1
rows1 = fc2_w[group1]
new_rows1 = covariance_match(rows1, mu_u, sqrt_cov_u)
print("\nGroup1 original norms:", [np.linalg.norm(r) for r in rows1])
print("Group1 new norms:", [np.linalg.norm(r) for r in new_rows1])
# Check new covariance
new_centered1 = new_rows1 - mu_u
new_cov1 = new_centered1 @ new_centered1.T / 4
print("Group1 new cov:\n", new_cov1)
print("Target cov:\n", cov_u)

# Apply to group2
rows2 = fc2_w[group2]
new_rows2 = covariance_match(rows2, mu_u, sqrt_cov_u)
print("\nGroup2 new norms:", [np.linalg.norm(r) for r in new_rows2])

# Build new fc2
new_fc2_w = fc2_w.copy()
new_fc2_w[group1] = new_rows1
new_fc2_w[group2] = new_rows2

# Biases: set to mean of unaffected biases
new_fc2_b = fc2_b.copy()
new_fc2_b[all_affected] = np.mean(fc2_b[unaff_idx])

print("\nFinal stats:")
for i in range(12):
    print(f"  row {i}: norm={np.linalg.norm(new_fc2_w[i]):.4f}, bias={new_fc2_b[i]:.4f}")

# Check zero-input logits
h0 = np.maximum(0, fc1_b)
logits = new_fc2_w @ h0 + new_fc2_b
print("\nZero-input logits:")
for i, l in enumerate(logits):
    print(f"  class {i}: {l:.4f}")

# Check pairwise dot products within groups
print("\nGroup1 pairwise dots:")
for i in range(4):
    for j in range(i+1, 4):
        print(f"  {group1[i]}·{group1[j]}: {np.dot(new_fc2_w[group1[i]], new_fc2_w[group1[j]]):.4f}")
print("Group2 pairwise dots:")
for i in range(4):
    for j in range(i+1, 4):
        print(f"  {group2[i]}·{group2[j]}: {np.dot(new_fc2_w[group2[i]], new_fc2_w[group2[j]]):.4f}")
print("Unaffected pairwise dots (for reference):")
for i in range(4):
    for j in range(i+1, 4):
        print(f"  {unaff_idx[i]}·{unaff_idx[j]}: {np.dot(fc2_w[unaff_idx[i]], fc2_w[unaff_idx[j]]):.4f}")
