# WHY: Compute E[h] for zero-mean Gaussian g with variance from W1, then build new W2 and b2 with flipped sources, orthogonalized targets, equal norms, and zero expected logits. Keep fc1 unchanged.
import numpy as np
from scipy.stats import norm as normal_dist

W1 = W['fc1_w']
b1 = W['fc1_b']
W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

# Compute E[h] assuming g ~ N(0, I)
var_a = np.sum(W1**2, axis=1)
sigma = np.sqrt(var_a)
mu = b1
alpha = mu / sigma
Phi = normal_dist.cdf(alpha)
phi = normal_dist.pdf(alpha)
E_h = mu * Phi + sigma * phi
print("E[h] mean:", np.mean(E_h))

# Unaffected and groups
unaff = [0, 1, 4, 7]
groupA_src = [2, 8, 10]
groupA_tgt = 3
groupB_src = [5, 9, 11]
groupB_tgt = 6

# Target norm: median of unaffected norms
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
print("Target norm:", target_norm)

new_W2 = np.zeros_like(W2)

# Unaffected: keep direction, rescale to target_norm
for i in unaff:
    n = np.linalg.norm(W2[i])
    if n > 1e-10:
        new_W2[i] = W2[i] / n * target_norm
    else:
        new_W2[i] = np.zeros(128)

# Source breeds: flip and rescale
all_sources = groupA_src + groupB_src
for i in all_sources:
    v = -W2[i]
    n = np.linalg.norm(v)
    if n > 1e-10:
        new_W2[i] = v / n * target_norm
    else:
        new_W2[i] = np.zeros(128)

# Target breeds: project off the span of the flipped source rows, then rescale
def process_target(target_idx, src_indices):
    w_tgt = W2[target_idx]
    # flipped sources (healthy estimates)
    src_flipped = -W2[src_indices]  # (3,128)
    # orthonormal basis for flipped sources
    Q, _ = np.linalg.qr(src_flipped.T)
    proj = Q @ (Q.T @ w_tgt)
    w_orth = w_tgt - proj
    n = np.linalg.norm(w_orth)
    if n > 1e-10:
        new_W2[target_idx] = w_orth / n * target_norm
    else:
        new_W2[target_idx] = np.zeros(128)

process_target(groupA_tgt, groupA_src)
process_target(groupB_tgt, groupB_src)

# Set biases to make expected logits zero
new_b2 = - new_W2 @ E_h

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New b2:", new_b2)
print("Expected logits:", new_W2 @ E_h + new_b2)

# Factor difference for fc2
old_aug = np.concatenate([W2, b2[:, None]], axis=1)
new_aug = np.concatenate([new_W2, new_b2[:, None]], axis=1)
D = new_aug - old_aug
U_svd, S_svd, Vt_svd = np.linalg.svd(D, full_matrices=False)
U2 = U_svd @ np.diag(S_svd)
V2 = Vt_svd
assert np.allclose(U2 @ V2, D, atol=1e-10)

# No change to fc1
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
