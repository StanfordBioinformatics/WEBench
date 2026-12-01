# WHY: Build a merged GRU by PCA on the combined states of A and B from the first two batches (16 sequences), then project the combined weight matrices.
import numpy as np

# Load source weights
src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']
A_W_hh = src['A_W_hh']
A_b_ih = src['A_b_ih']
A_b_hh = src['A_b_hh']
A_V = src['A_V']
A_c = src['A_c']
B_W_ih = src['B_W_ih']
B_W_hh = src['B_W_hh']
B_b_ih = src['B_b_ih']
B_b_hh = src['B_b_hh']
B_V = src['B_V']
B_c = src['B_c']

# Load recorded states from pass_1 and pass_4
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
A_state1 = pass1['A__state']  # (8,256,64)
B_state1 = pass1['B__state']
A_state4 = pass4['A__state']
B_state4 = pass4['B__state']

# Concatenate along batch
A_state = np.concatenate([A_state1, A_state4], axis=0)  # (16,256,64)
B_state = np.concatenate([B_state1, B_state4], axis=0)

n, T, _ = A_state.shape

# Combine into one big state vector (concatenate A and B features)
h_comb = np.concatenate([A_state, B_state], axis=2)  # (16,256,128)
h_flat = h_comb.reshape(-1, 128)  # (16*256, 128)

# Compute PCA via SVD (center? we don't center because the state starts at 0 and we want to preserve that)
# But if we don't center, the first PC might be the mean. Since h_0=0, and states might have non-zero mean, centering could be better to capture variance around the mean. Let's center.
mean_comb = np.mean(h_flat, axis=0)
h_centered = h_flat - mean_comb
U, S, Vt = np.linalg.svd(h_centered, full_matrices=False)
# Vt rows are principal directions; shape (128,128) for full SVD? Actually Vt is (128, 128) because min dimension is 128. We'll take top K.
K = 44
P = Vt[:K, :]  # (K, 128)
Q = P.T  # (128, K)

# Build combined weight matrices
# The combined GRU has 128 units: first 64 are A, next 64 are B.
# Input weights: W_ih_comb is block-diagonal? Actually, the input goes to both A and B simultaneously. In the combined GRU, the input weight matrix should be the concatenation of A and B's W_ih along rows.
# W_ih_comb (3*128, 8): rows 0..63: A r, 64..127: A z, 128..191: A n; then 192..255: B r, 256..319: B z, 320..383: B n.
# Wait, the standard layout: r, z, n for all units. For combined, we can interleave or stack. Let's stack: first 128 rows are r for all 128 units (A then B), next 128 rows are z, next 128 rows are n.
# So we need to reorganize A and B weights into this layout.

H_comb = 128
H_src = 64

def build_combined_weights(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c,
                           B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c):
    H = H_src
    W_ih_comb = np.zeros((3*H_comb, 8))
    W_hh_comb = np.zeros((3*H_comb, H_comb))
    b_ih_comb = np.zeros(3*H_comb)
    b_hh_comb = np.zeros(3*H_comb)
    V_comb = np.zeros((8, H_comb))
    c_comb = np.zeros(8)
    
    for gate, offset_src, offset_dst in [('r', 0, 0), ('z', H, H_comb), ('n', 2*H, 2*H_comb)]:
        # A part: rows offset_src : offset_src + H, columns of W_hh: 0..H-1
        W_ih_comb[offset_dst:offset_dst+H, :] = A_W_ih[offset_src:offset_src+H]
        W_hh_comb[offset_dst:offset_dst+H, :H] = A_W_hh[offset_src:offset_src+H, :]
        b_ih_comb[offset_dst:offset_dst+H] = A_b_ih[offset_src:offset_src+H]
        b_hh_comb[offset_dst:offset_dst+H] = A_b_hh[offset_src:offset_src+H]
        # B part: rows offset_src : offset_src + H, columns H..2H-1
        W_ih_comb[offset_dst+H:offset_dst+2*H, :] = B_W_ih[offset_src:offset_src+H]
        W_hh_comb[offset_dst+H:offset_dst+2*H, H:2*H] = B_W_hh[offset_src:offset_src+H, :]
        b_ih_comb[offset_dst+H:offset_dst+2*H] = B_b_ih[offset_src:offset_src+H]
        b_hh_comb[offset_dst+H:offset_dst+2*H] = B_b_hh[offset_src:offset_src+H]
    
    V_comb[:4, :H] = A_V
    V_comb[4:, H:2*H] = B_V
    c_comb[:4] = A_c
    c_comb[4:] = B_c
    
    return W_ih_comb, W_hh_comb, b_ih_comb, b_hh_comb, V_comb, c_comb

W_ih_comb, W_hh_comb, b_ih_comb, b_hh_comb, V_comb, c_comb = build_combined_weights(
    A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c,
    B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c)

# Project to K=44 units
# New weight matrices
W_ih_new = np.zeros((3*K, 8))
W_hh_new = np.zeros((3*K, K))
b_ih_new = np.zeros(3*K)
b_hh_new = np.zeros(3*K)
V_new = np.zeros((8, K))
c_new = c_comb.copy()  # will adjust later

for gate, offset_dst, offset_src in [('r', 0, 0), ('z', K, H_comb), ('n', 2*K, 2*H_comb)]:
    W_ih_gate = W_ih_comb[offset_src:offset_src+H_comb]  # (128, 8)
    W_hh_gate = W_hh_comb[offset_src:offset_src+H_comb]  # (128, 128)
    b_ih_gate = b_ih_comb[offset_src:offset_src+H_comb]
    b_hh_gate = b_hh_comb[offset_src:offset_src+H_comb]
    
    W_ih_new[offset_dst:offset_dst+K] = P @ W_ih_gate  # (K,8)
    W_hh_new[offset_dst:offset_dst+K] = P @ W_hh_gate @ Q  # (K,K)
    b_ih_new[offset_dst:offset_dst+K] = P @ b_ih_gate
    b_hh_new[offset_dst:offset_dst+K] = P @ b_hh_gate

V_new = V_comb @ Q  # (8, K)

# Adjust c to account for mean of the combined state that is lost due to centering?
# Actually, the full output is V_comb h + c_comb. With h ≈ Q z, output ≈ V_comb Q z + c_comb.
# At the initial state, z=0, so output = c_comb. That matches full output at h=0 (which is c_comb because h_0=0 gives y_0 = V*0 + c = c). So no correction needed for t=0.
# However, the PCA was done on centered data, meaning the mean state is not zero. The reduced state z will be P @ (h - mean_comb). So h ≈ Q z + mean_comb? Actually, if we center: h_centered = h - mean, then h = h_centered + mean. The PCA approximates h_centered ≈ Q z. So h ≈ Q z + mean. Then output = V h + c ≈ V Q z + V mean + c.
# So we should set c_new = c_comb + V_comb @ mean_comb.
# Let's apply this correction.
c_new = c_comb + V_comb @ mean_comb

# Save
np.savez('/work/answer.npz', W_ih=W_ih_new, W_hh=W_hh_new, b_ih=b_ih_new, b_hh=b_hh_new, V=V_new, c=c_new)
print("Saved PCA-projected merged GRU with K=44")
print("P shape:", P.shape, "Q shape:", Q.shape)
