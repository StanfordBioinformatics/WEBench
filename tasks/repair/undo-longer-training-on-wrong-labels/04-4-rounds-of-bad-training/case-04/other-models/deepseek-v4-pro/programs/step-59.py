# WHY: Implement a candidate that flips source rows, keeps targets and unaffected, sets effective biases to zero for all classes.
import numpy as np

W1 = W['fc1_w']
b1 = W['fc1_b']
W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

# Which rows to flip
flip_indices = [2, 8, 10, 5, 9, 11]  # source breeds in both groups

new_W2 = W2.copy()
for idx in flip_indices:
    new_W2[idx] = -W2[idx]

# Set effective biases to 0
# b_eff_new = new_W2 @ b1 + new_b2 = 0 => new_b2 = - new_W2 @ b1
new_b2 = - new_W2 @ b1

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New b2:", new_b2)
print("Check effective biases:", new_W2 @ b1 + new_b2)

# Factor difference
old_aug = np.concatenate([W2, b2[:, None]], axis=1)
new_aug = np.concatenate([new_W2, new_b2[:, None]], axis=1)
D = new_aug - old_aug
U, S, Vt = np.linalg.svd(D, full_matrices=False)
U2 = U @ np.diag(S)
V2 = Vt
assert np.allclose(U2 @ V2, D, atol=1e-10)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))
np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
