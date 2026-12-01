# WHY: Compute cross-similarity between A and B units using weight features.
import numpy as np

A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']
B_W_ih = W['B_W_ih']; B_W_hh = W['B_W_hh']; B_b_ih = W['B_b_ih']; B_b_hh = W['B_b_hh']; B_V = W['B_V']
H = 64

def unit_feat(W_ih, W_hh, b_ih, b_hh, V, i):
    return np.concatenate([
        W_ih[i,:], W_ih[i+H,:], W_ih[i+2*H,:],
        W_hh[i,:], W_hh[i+H,:], W_hh[i+2*H,:],
        [b_ih[i], b_ih[i+H], b_ih[i+2*H]],
        [b_hh[i], b_hh[i+H], b_hh[i+2*H]],
        V[:, i]
    ])

feat_A = np.array([unit_feat(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, i) for i in range(H)])
feat_B = np.array([unit_feat(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, i) for i in range(H)])
feat_A_norm = feat_A / (np.linalg.norm(feat_A, axis=1, keepdims=True) + 1e-12)
feat_B_norm = feat_B / (np.linalg.norm(feat_B, axis=1, keepdims=True) + 1e-12)
cross_sim = feat_A_norm @ feat_B_norm.T
best_match = np.max(cross_sim, axis=1)
print("Max cross similarity (sorted top 10):", np.sort(best_match)[-10:][::-1])
pairs = np.argwhere(cross_sim > 0.8)
print(f"Number of pairs > 0.8: {pairs.shape[0]}")
for i,j in pairs[:10]:
    print(f"  A{i} - B{j}: {cross_sim[i,j]:.4f}")
