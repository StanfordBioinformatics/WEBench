# WHY: Compute the SVD of the combined state from pass 1 (A and B), take top 44 right singular vectors as basis for reduced model, then project mega-GRU weights to build candidate 2.
import numpy as np

# Load pass 1 states
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (4,256,64)
B_state = data['B__state']  # (4,256,64)

# Concatenate states into combined (n_T, 128)
n_seq, T, H_A = A_state.shape
H_B = B_state.shape[2]
combined = np.concatenate([A_state.reshape(-1, H_A), B_state.reshape(-1, H_B)], axis=1)  # (1024, 128)
print("Combined state shape:", combined.shape)

# Center (mean over time and sequences)
mean_combined = combined.mean(axis=0, keepdims=True)
combined_c = combined - mean_combined

# SVD
U, s, Vt = np.linalg.svd(combined_c, full_matrices=False)
print("Singular values top 50:", s[:50])
cumvar = np.cumsum(s**2) / np.sum(s**2)
print("Cumulative variance for top k:")
for k in [10, 20, 30, 40, 44]:
    print(f"  k={k}: {cumvar[k-1]:.6f}")

# Take top 44 right singular vectors as basis for state space
V_basis = Vt[:44, :].T  # (128, 44)  (columns are basis vectors)
print("V_basis shape:", V_basis.shape)

# Now construct mega-GRU weight matrices
# Source weights
A_W_ih = W['A_W_ih']  # (192,8)
A_W_hh = W['A_W_hh']  # (192,64)
A_b_ih = W['A_b_ih']  # (192,)
A_b_hh = W['A_b_hh']  # (192,)
A_V = W['A_V']        # (4,64)
A_c = W['A_c']        # (4,)

B_W_ih = W['B_W_ih']
B_W_hh = W['B_W_hh']
B_b_ih = W['B_b_ih']
B_b_hh = W['B_b_hh']
B_V = W['B_V']
B_c = W['B_c']

# Helper to build mega matrices for one gate type (r, z, n)
def build_mega_gate(A_W_ih_g, A_W_hh_g, A_b_ih_g, A_b_hh_g,
                    B_W_ih_g, B_W_hh_g, B_b_ih_g, B_b_hh_g):
    # Each is (64,8) or (64,64) or (64,)
    # Stack input weights: (128, 8)
    W_ih_mega = np.concatenate([A_W_ih_g, B_W_ih_g], axis=0)
    # Recurrent weights: block diagonal (128, 128)
    W_hh_mega = np.zeros((128, 128))
    W_hh_mega[:64, :64] = A_W_hh_g
    W_hh_mega[64:, 64:] = B_W_hh_g
    # Biases
    b_ih_mega = np.concatenate([A_b_ih_g, B_b_ih_g])
    b_hh_mega = np.concatenate([A_b_hh_g, B_b_hh_g])
    return W_ih_mega, W_hh_mega, b_ih_mega, b_hh_mega

# Slices
# A: r=0:64, z=64:128, n=128:192
# B: same
gate_slices = {'r': slice(0,64), 'z': slice(64,128), 'n': slice(128,192)}

# Build mega for each gate
mega_W_ih = {}
mega_W_hh = {}
mega_b_ih = {}
mega_b_hh = {}

for gate, sl in gate_slices.items():
    w_ih, w_hh, b_ih, b_hh = build_mega_gate(
        A_W_ih[sl, :], A_W_hh[sl, :], A_b_ih[sl], A_b_hh[sl],
        B_W_ih[sl, :], B_W_hh[sl, :], B_b_ih[sl], B_b_hh[sl]
    )
    mega_W_ih[gate] = w_ih  # (128,8)
    mega_W_hh[gate] = w_hh  # (128,128)
    mega_b_ih[gate] = b_ih  # (128,)
    mega_b_hh[gate] = b_hh  # (128,)

# Now project to reduced space using V_basis
# For each gate, reduced parameters:
# W_ih_red = V_basis^T @ W_ih_mega  (44 x 8)
# W_hh_red = V_basis^T @ W_hh_mega @ V_basis  (44 x 44)
# b_ih_red = V_basis^T @ b_ih_mega  (44,)
# b_hh_red = V_basis^T @ b_hh_mega  (44,)

# Also output mega:
V_mega = np.zeros((8, 128))
V_mega[:4, :64] = A_V
V_mega[4:, 64:] = B_V
c_mega = np.concatenate([A_c, B_c])  # (8,)

# Reduced output:
V_red = V_mega @ V_basis  # (8,44)
c_red = c_mega

# Build reduced GRU parameters
H_new = 44
W_ih_new = np.zeros((3*H_new, 8))
W_hh_new = np.zeros((3*H_new, H_new))
b_ih_new = np.zeros(3*H_new)
b_hh_new = np.zeros(3*H_new)

for idx, gate in enumerate(['r', 'z', 'n']):
    start = idx * H_new
    end = (idx + 1) * H_new
    W_ih_new[start:end, :] = V_basis.T @ mega_W_ih[gate]
    W_hh_new[start:end, :] = V_basis.T @ mega_W_hh[gate] @ V_basis
    b_ih_new[start:end] = V_basis.T @ mega_b_ih[gate]
    b_hh_new[start:end] = V_basis.T @ mega_b_hh[gate]

# Also we should consider the initial state: in original, h_0=0, so s_0=0, so a_0 = V_basis^T s_0 = 0. That's consistent with h_0=0 for reduced GRU.

# But wait: The reduced GRU state a_t will evolve according to the projected equations. However, the projection we used is based on the centered data. The mean of the combined state is not zero. Should we include the mean? The GRU dynamics are not translation-invariant. If we use V_basis from centered data, the reduced state a_t ≈ V_basis^T (s_t - mean_s). But our reduced GRU starts from a_0 = 0, which corresponds to s_0 = 0, so a_0_true = V_basis^T (0 - mean_s) = -V_basis^T mean_s. That's not zero. To fix, we could either adjust the initial state (not allowed, h_0=0 fixed) or adjust the biases to account for the mean shift.

# Actually, the proper POD reduction with a shift: we approximate s_t ≈ mean_s + V_basis a_t. Then a_t = V_basis^T (s_t - mean_s). The dynamics for a_t can be derived by substituting into the original equations. But that leads to constant terms. Alternatively, we can include the mean as an additional basis vector? Usually POD is done on centered data, and the mean is treated separately. In our reduced GRU, we have no mechanism to add a constant offset to the state (h_0=0). However, we can absorb the mean into the biases by modifying b_ih and b_hh to account for the fact that the state is not centered. Let's derive properly.

# We want the reduced state a_t such that the full state s_t ≈ V_basis a_t + mean_s? Actually, the SVD gives the best low-rank approximation of the centered data. The optimal reconstruction of the original state is s ≈ V_basis a + mean_s, where a = V_basis^T (s - mean_s). If we set a_0 = 0, then the initial reconstructed state is mean_s, not 0. But the true initial state is 0. So there's a discrepancy at t=0. However, for t>0, the state might be well represented. We could adjust the reduced GRU's biases to shift the equilibrium.

# Alternatively, we can perform SVD on the uncentered data, so the first singular vector captures the mean. Then the basis includes the mean direction. Let's try that: SVD without centering. Then the projection a = V_basis^T s. The reduced GRU state a_0 = V_basis^T s_0 = 0. That's consistent. But the low-rank approximation s ≈ V_basis a will be worse because the mean dominates the first singular value and the rest capture variations around it. Actually, including the mean in the basis is fine; we have 44 basis vectors, they can include the mean direction. Let's redo SVD without centering.

# Let's compute SVD on uncentered combined state:
U2, s2, Vt2 = np.linalg.svd(combined, full_matrices=False)
V_basis2 = Vt2[:44, :].T  # (128, 44)
print("V_basis2 shape:", V_basis2.shape)
print("Top singular values uncentered:", s2[:10])

# Use V_basis2 for projection.
# Recompute reduced parameters with V_basis2
V_basis = V_basis2

# Project mega weights
for idx, gate in enumerate(['r', 'z', 'n']):
    start = idx * H_new
    end = (idx + 1) * H_new
    W_ih_new[start:end, :] = V_basis.T @ mega_W_ih[gate]
    W_hh_new[start:end, :] = V_basis.T @ mega_W_hh[gate] @ V_basis
    b_ih_new[start:end] = V_basis.T @ mega_b_ih[gate]
    b_hh_new[start:end] = V_basis.T @ mega_b_hh[gate]

V_red = V_mega @ V_basis
c_red = c_mega

# Save candidate 2
np.savez('/work/answer.npz',
         W_ih=W_ih_new,
         W_hh=W_hh_new,
         b_ih=b_ih_new,
         b_hh=b_hh_new,
         V=V_red,
         c=c_red)
print("Candidate 2 (POD projection) saved.")
print("Norms: W_ih", np.linalg.norm(W_ih_new), "W_hh", np.linalg.norm(W_hh_new))
