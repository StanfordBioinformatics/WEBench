# WHY: Compute effective biases for candidate 7 (flip sources, subtract target projection, rescale).
import numpy as np

W1 = W['fc1_w']
b1 = W['fc1_b']

# Load candidate 7's W2 and b2 by reconstructing from the saved U2,V2
cand = np.load('/work/answer.npz')
U2 = cand['U2']
V2 = cand['V2']
W2_orig = W['fc2_w']
b2_orig = W['fc2_b']
old_aug = np.concatenate([W2_orig, b2_orig[:, None]], axis=1)
D = U2 @ V2
new_aug = old_aug + D
W2_cand = new_aug[:, :-1]
b2_cand = new_aug[:, -1]
print("W2_cand norms:", np.linalg.norm(W2_cand, axis=1))
print("b2_cand:", b2_cand)

b_eff_cand = W2_cand @ b1 + b2_cand
print("Effective biases candidate:", b_eff_cand)

# Compare with source effective biases
W2_src = W['fc2_w']
b2_src = W['fc2_b']
b_eff_src = W2_src @ b1 + b2_src
print("Effective biases source:", b_eff_src)

# The candidate's effective biases are still very different from each other.
# We should aim to make b_eff similar across all classes, or at least similar to the median of unaffected.
