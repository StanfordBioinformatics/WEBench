# WHY: Compute pairwise cosine similarity between units of A to see if any are highly similar and can be merged.
import numpy as np
A_W_ih = W['A_W_ih']
A_W_hh = W['A_W_hh']
A_b_ih = W['A_b_ih']
A_b_hh = W['A_b_hh']
A_V = W['A_V']
H = 64

# Build feature vectors for each unit
feat = []
for i in range(H):
    v = np.concatenate([
        A_W_ih[i, :], A_W_ih[i+H, :], A_W_ih[i+2*H, :],
        A_W_hh[i, :], A_W_hh[i+H, :], A_W_hh[i+2*H, :],
        [A_b_ih[i], A_b_ih[i+H], A_b_ih[i+2*H]],
        [A_b_hh[i], A_b_hh[i+H], A_b_hh[i+2*H]],
        A_V[:, i]
    ])
    feat.append(v)
feat = np.array(feat)  # (64, 226)
# Normalize
norms = np.linalg.norm(feat, axis=1, keepdims=True)
feat_norm = feat / (norms + 1e-12)
sim = feat_norm @ feat_norm.T
np.fill_diagonal(sim, -1)
max_sim = np.max(sim, axis=1)
print("Max similarity of each unit to another:", np.sort(max_sim)[::-1][:10])
# Pairs with similarity > 0.9
pairs = np.argwhere(sim > 0.9)
print("Pairs with similarity > 0.9:")
for i,j in pairs:
    if i < j:
        print(f"  {i} - {j}: {sim[i,j]:.4f}")
