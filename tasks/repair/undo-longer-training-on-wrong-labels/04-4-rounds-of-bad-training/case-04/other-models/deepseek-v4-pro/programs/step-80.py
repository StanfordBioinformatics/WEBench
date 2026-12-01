# WHY: Implement repair: compute E[h] from g ~ N(0,I) analytically, set new W2 by flipping source rows and rescaling all rows to median unaffected norm, set new b2 such that expected logits are zero, factor into U2,V2.
import numpy as np
from scipy.stats import norm as normal_dist

W1 = W['fc1_w']
b1 = W['fc1_b']
W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

# Compute E[h]
var_a = np.sum(W1**2, axis=1)
sigma = np.sqrt(var_a)
mu = b1
alpha = mu / sigma
Phi = normal_dist.cdf(alpha)
phi = normal_dist.pdf(alpha)
E_h = mu * Phi + sigma * phi
print("E[h] mean:", np.mean(E_h))

# Determine target norm from unaffected
unaff = [0, 1, 4, 7]
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
print("Target norm:", target_norm)

# Flip source rows
source_indices = [2, 8, 10, 5, 9, 11]
new_W2 = W2.copy()
for i in source_indices:
    new_W2[i] = -W2[i]

# Rescale all rows to target_norm
for i in range(12):
    n = np.linalg.norm(new_W2[i])
    if n > 1e-10:
        new_W2[i] = new_W2[i] / n * target_norm

# Set new biases so that E[z] = new_W2 @ E_h + new_b2 = 0
new_b2 = - new_W2 @ E_h

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New b2:", new_b2)
print("Expected logits:", new_W2 @ E_h + new_b2)

# Factor difference for fc2
old_aug = np.concatenate([W2, b2[:, None]], axis=1)
new_aug = np.concatenate([new_W2, new_b2[:, None]], axis=1)
D = new_aug - old_aug
U, S, Vt = np.linalg.svd(D, full_matrices=False)
U2 = U @ np.diag(S)
V2 = Vt
assert np.allclose(U2 @ V2, D, atol=1e-10)

# No change to fc1
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
