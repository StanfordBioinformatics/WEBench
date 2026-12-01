# WHY: Implement a repair with zero-mean rows, flipping sources, projecting target off sources, rescaling, and balancing biases.
import numpy as np

W1 = W['fc1_w']
b1 = W['fc1_b']
W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()

unaff = [0, 1, 4, 7]
groupA_src = [2, 8, 10]
groupA_tgt = 3
groupB_src = [5, 9, 11]
groupB_tgt = 6

# 1. Statistics from unaffected (before any changes)
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
b_eff_unaff = W2[unaff] @ b1 + b2[unaff]
target_beff = np.median(b_eff_unaff)
print("Target norm:", target_norm)
print("Unaffected effective biases:", b_eff_unaff, "median:", target_beff)

# 2. Initial new W2: copy faulty, then modify affected
new_W2 = W2.copy()

def process_group(sources, target):
    w_src = new_W2[sources]  # 3x128
    w_tgt = new_W2[target]   # 128
    
    # Flip sources
    w_src_healthy = -w_src  # 3x128
    
    # Remove from target the projection onto the span of flipped sources
    Q, _ = np.linalg.qr(w_src_healthy.T)  # 128x3
    proj = Q @ (Q.T @ w_tgt)
    w_tgt_healthy = w_tgt - proj
    
    # Rescale all to target_norm
    for i, idx in enumerate(sources):
        v = w_src_healthy[i]
        n = np.linalg.norm(v)
        if n > 1e-10:
            v = v / n * target_norm
        else:
            v = np.zeros(128)
        new_W2[idx] = v
    n_tgt = np.linalg.norm(w_tgt_healthy)
    if n_tgt > 1e-10:
        w_tgt_healthy = w_tgt_healthy / n_tgt * target_norm
    else:
        w_tgt_healthy = np.zeros(128)
    new_W2[target] = w_tgt_healthy

process_group(groupA_src, groupA_tgt)
process_group(groupB_src, groupB_tgt)

# 3. Make rows zero-mean (optional, but helps balance)
mean_row = np.mean(new_W2, axis=0)
new_W2 = new_W2 - mean_row  # subtract mean from all rows

# 4. Set desired effective biases
b_eff_desired = np.zeros(12)
for i in unaff:
    b_eff_desired[i] = b_eff_unaff[i]  # keep unaffected original effective biases
for i in range(12):
    if i not in unaff:
        b_eff_desired[i] = target_beff  # set affected to median of unaffected

# 5. Compute new biases
new_b2 = b_eff_desired - new_W2 @ b1

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New b2:", new_b2)
print("New effective biases:", new_W2 @ b1 + new_b2)

# Cosine similarity
norm_new = np.linalg.norm(new_W2, axis=1, keepdims=True) + 1e-10
sim_new = (new_W2 / norm_new) @ (new_W2 / norm_new).T
print("New cosine similarity:")
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(sim_new)

# Factor difference for fc2
old_aug = np.concatenate([W2, b2[:, None]], axis=1)
new_aug = np.concatenate([new_W2, new_b2[:, None]], axis=1)
D = new_aug - old_aug
U, S, Vt = np.linalg.svd(D, full_matrices=False)
U2 = U @ np.diag(S)
V2 = Vt
assert np.allclose(U2 @ V2, D, atol=1e-10)

# No change to fc1 for now
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
