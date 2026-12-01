# WHY: Final repair: flip source rows (rescaling to median unaffected norm), compute target row via sum conservation (then rescale), set biases to median effective bias of unaffected, keep unaffected rows unchanged. Factor difference into U2, V2. Keep fc1 unchanged.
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

# 1. Statistics from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
b_eff_all = W2 @ b1 + b2
b_eff_unaff = b_eff_all[unaff]
target_beff = np.median(b_eff_unaff)
print("Target norm:", target_norm)
print("Target effective bias:", target_beff)

new_W2 = W2.copy()
new_b2 = b2.copy()

def process_group(sources, target):
    # Faulty source rows
    w_src_f = new_W2[sources]  # (3, 128)
    w_tgt_f = new_W2[target]   # (128,)
    
    # Flip and rescale source rows to target_norm
    v_src = []
    for w in w_src_f:
        n = np.linalg.norm(w)
        if n > 1e-10:
            v = -w / n * target_norm
        else:
            v = np.zeros(128)
        v_src.append(v)
    v_src = np.array(v_src)
    
    # Sum of faulty rows in the group
    S_f = np.sum(w_src_f, axis=0) + w_tgt_f
    
    # Estimated healthy target row via sum conservation
    v_tgt = S_f - np.sum(v_src, axis=0)
    
    # Rescale target to target_norm
    n_tgt = np.linalg.norm(v_tgt)
    if n_tgt > 1e-10:
        v_tgt = v_tgt / n_tgt * target_norm
    else:
        v_tgt = np.zeros(128)
    
    # Update new_W2
    for i, idx in enumerate(sources):
        new_W2[idx] = v_src[i]
    new_W2[target] = v_tgt

process_group(groupA_src, groupA_tgt)
process_group(groupB_src, groupB_tgt)

# 2. Set biases for affected to target_beff, keep unaffected as is
for i in range(12):
    if i not in unaff:
        new_b2[i] = target_beff - np.dot(new_W2[i], b1)
    # else keep original b2 (already copied)

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New b2:", new_b2)
b_eff_new = new_W2 @ b1 + new_b2
print("New effective biases:", b_eff_new)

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
U_svd, S_svd, Vt_svd = np.linalg.svd(D, full_matrices=False)
U2 = U_svd @ np.diag(S_svd)
V2 = Vt_svd
assert np.allclose(U2 @ V2, D, atol=1e-10)

# No change to fc1
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
