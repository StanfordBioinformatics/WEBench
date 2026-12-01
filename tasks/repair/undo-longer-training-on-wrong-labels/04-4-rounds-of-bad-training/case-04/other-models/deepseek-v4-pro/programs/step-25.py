# WHY: Design a repair where for each affected group we keep the target row unchanged, and for source rows we remove the projection onto the target row, orthogonalize among themselves, rescale to median unaffected norm, and set biases via formula. Then factor into U2,V2.
import numpy as np
from scipy.optimize import linear_sum_assignment

W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA_sources = [2, 8, 10]
groupA_target = 3
groupB_sources = [5, 9, 11]
groupB_target = 6

# Reference statistics from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
k_vals = b2[unaff] + 0.5 * unaff_norms**2
k_target = np.median(k_vals)
print("Target norm:", target_norm, "k:", k_target)

new_W2 = W2.copy()
new_b2 = b2.copy()

def process_group(sources, target):
    w_target = new_W2[target]
    # Keep target unchanged
    # For each source, remove projection onto target
    w_sources = []
    for idx in sources:
        w = new_W2[idx]
        # remove projection onto target
        proj = np.dot(w, w_target) / np.dot(w_target, w_target) * w_target
        w_orth = w - proj
        w_sources.append(w_orth)
    # Now orthogonalize source vectors among themselves using QR
    # Stack as rows
    A = np.array(w_sources)  # (3, 128)
    # We want to assign each source a new direction that is a linear combination of the current ones, but orthogonal.
    # Use QR decomposition of A.T to get orthonormal basis for the row space.
    Q, R = np.linalg.qr(A.T)  # Q: 128x3, R: 3x3
    # The original rows are A = R.T @ Q.T
    # The columns of Q are an orthonormal basis for the span of the source rows.
    # We can assign each source to one of the Q columns, choosing the assignment that maximizes absolute cosine similarity.
    # Compute similarities between original A and Q columns
    sim = A @ Q  # (3x128) @ (128x3) = (3x3)
    # Use Hungarian algorithm to match
    cost = -np.abs(sim)
    row_ind, col_ind = linear_sum_assignment(cost)
    new_rows = np.zeros((len(sources), 128))
    for i, idx in enumerate(sources):
        j = col_ind[i]
        # sign to keep original direction as much as possible
        s = np.sign(sim[i, j])
        if s == 0:
            s = 1
        new_rows[i] = s * Q[:, j] * target_norm
        # set in new_W2
        new_W2[idx] = new_rows[i]
        new_b2[idx] = -0.5 * target_norm**2 + k_target
    # target row norm and bias? Keep as is, but we might want to adjust its bias? Keep as is for now.

process_group(groupA_sources, groupA_target)
process_group(groupB_sources, groupB_target)

# Also, what about the target rows themselves? Their norms might be off. We can optionally rescale them to target_norm and adjust bias, but they might be fine. Let's keep them as is for now.

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New biases:", new_b2)

# Cosine similarity
norm_new = np.linalg.norm(new_W2, axis=1, keepdims=True) + 1e-10
sim_new = (new_W2 / norm_new) @ (new_W2 / norm_new).T
print("New cosine similarity:")
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim_new)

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
