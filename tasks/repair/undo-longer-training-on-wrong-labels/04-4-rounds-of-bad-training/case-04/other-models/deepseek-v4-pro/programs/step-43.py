# WHY: Implement a repair that estimates healthy source rows by flipping faulty ones, estimates healthy target row by removing the sum of source rows from the faulty target, rescales all to median unaffected norm, and sets biases via unaffected formula.
import numpy as np

W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA_src = [2, 8, 10]
groupA_tgt = 3
groupB_src = [5, 9, 11]
groupB_tgt = 6

# Compute target norm and k from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
k_vals = b2[unaff] + 0.5 * unaff_norms**2
k_target = np.median(k_vals)
print("Target norm:", target_norm, "k:", k_target)

new_W2 = W2.copy()
new_b2 = b2.copy()

def process_group(sources, target):
    # Get current source rows
    w_src = new_W2[sources]  # (3, 128)
    w_tgt = new_W2[target]   # (128,)
    
    # Estimate healthy source directions by flipping (negating) the faulty ones
    w_src_healthy_est = -w_src  # (3, 128)
    
    # Estimate healthy target direction by removing the sum of source contributions
    # Assume w_tgt_faulty = w_tgt_healthy + sum_i c_i * w_src_healthy_est_i? 
    # Actually, the gradient added to target is proportional to the source features, which are aligned with w_src_healthy.
    # So w_tgt_faulty = w_tgt_healthy + A * sum(w_src_healthy_est) for some scalar A.
    # We can estimate w_tgt_healthy by subtracting the projection of w_tgt_faulty onto the span of w_src_healthy_est.
    # First, orthonormalize the estimated source directions
    Q, _ = np.linalg.qr(w_src_healthy_est.T)  # Q: 128x3
    # Remove from target the projection onto Q
    proj = Q @ (Q.T @ w_tgt)
    w_tgt_healthy_est = w_tgt - proj
    
    # Rescale all to target_norm
    for i, idx in enumerate(sources):
        v = w_src_healthy_est[i]
        n = np.linalg.norm(v)
        if n > 1e-10:
            v = v / n * target_norm
        else:
            v = np.zeros(128)
        new_W2[idx] = v
        new_b2[idx] = -0.5 * target_norm**2 + k_target
    
    n_tgt = np.linalg.norm(w_tgt_healthy_est)
    if n_tgt > 1e-10:
        w_tgt_healthy_est = w_tgt_healthy_est / n_tgt * target_norm
    else:
        w_tgt_healthy_est = np.zeros(128)
    new_W2[target] = w_tgt_healthy_est
    new_b2[target] = -0.5 * target_norm**2 + k_target

process_group(groupA_src, groupA_tgt)
process_group(groupB_src, groupB_tgt)

# Keep unaffected rows unchanged (already copied)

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
