# WHY: Compute expected logits of the current candidate under the analytical E[h] to see if they are balanced.
import numpy as np
from scipy.stats import norm as normal_dist

# Load current candidate (the last saved, which is the "sum conservation and orthogonal decomposition" one? Actually, the last saved was the one with "New row norms: ..." and "New cosine similarity: ...". We need to load the specific one we want. The last saved was from the block "Implement repair: source rows = -faulty, target row = faulty + sum(source faulty), rescale all affected...". Let's load that.
cand = np.load('/work/answer.npz')
U2 = cand['U2']
V2 = cand['V2']
W2_orig = W['fc2_w']
b2_orig = W['fc2_b']
old_aug = np.concatenate([W2_orig, b2_orig[:, None]], axis=1)
D = U2 @ V2
new_aug = old_aug + D
W2_new = new_aug[:, :-1]
b2_new = new_aug[:, -1]

# Compute E[h] analytically (assuming g ~ N(0,I))
W1 = W['fc1_w']
b1 = W['fc1_b']
var_a = np.sum(W1**2, axis=1)
sigma = np.sqrt(var_a)
mu = b1
alpha = mu / sigma
Phi = normal_dist.cdf(alpha)
phi = normal_dist.pdf(alpha)
E_h = mu * Phi + sigma * phi

E_z = W2_new @ E_h + b2_new
print("Expected logits for current candidate:")
for i in range(12):
    print(f"  {i}: {E_z[i]:.4f}")

# Also compute for source network
W2_src = W['fc2_w']
b2_src = W['fc2_b']
E_z_src = W2_src @ E_h + b2_src
print("\nExpected logits for source network:")
for i in range(12):
    print(f"  {i}: {E_z_src[i]:.4f}")
