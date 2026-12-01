# WHY: Greedy selection on combined 128 units (20 sequences) to pick 44 kept units, then build reduced GRU with affine compensation using summary statistics (mean and covariance).
import numpy as np

# Load state data
pass1 = np.load('/work/pass_1.npz')
A1 = pass1['A__state']  # (4,256,64)
B1 = pass1['B__state']
pass12 = np.load('/work/pass_12.npz')
A12 = pass12['A__state']  # (16,256,64)
pass13 = np.load('/work/pass_13.npz')
B13 = pass13['B__state']  # (16,256,64)

A_state = np.concatenate([A1, A12], axis=0)  # (20,256,64)
B_state = np.concatenate([B1, B13], axis=0)

# Combine into (T_total, 128)
T_total = A_state.shape[0] * A_state.shape[1]
combined = np.concatenate([A_state.reshape(T_total, 64), B_state.reshape(T_total, 64)], axis=1)  # (5120, 128)
print("Combined shape:", combined.shape)

# Compute mean and covariance
mean = combined.mean(axis=0)  # (128,)
cov = np.cov(combined, rowvar=False)  # (128, 128)
# Add small ridge for numerical stability
ridge = 1e-8
cov += ridge * np.eye(128)

# Greedy selection to maximize conditional variance reduction
def greedy_select(cov, K):
    n = cov.shape[0]
    remaining = list(range(n))
    selected = []
    total_var = np.trace(cov)
    for _ in range(K):
        best_trace = np.inf
        best_unit = None
        for unit in remaining:
            S = selected + [unit]
            cov_SS = cov[np.ix_(S, S)]
            try:
                inv_SS = np.linalg.inv(cov_SS)
            except np.linalg.LinAlgError:
                inv_SS = np.linalg.pinv(cov_SS)
            cov_all_S = cov[:, S]
            cond_cov = cov - cov_all_S @ inv_SS @ cov_all_S.T
            trace_cond = np.trace(cond_cov)
            if trace_cond < best_trace:
                best_trace = trace_cond
                best_unit = unit
        selected.append(best_unit)
        remaining.remove(best_unit)
        # print progress occasionally
    return selected

print("Running greedy selection on 128 units to pick 44...")
selected = greedy_select(cov, 44)
print("Selected 44 units (0-63 A, 64-127 B):")
print(selected)

# Count how many from A and B
nA = sum(1 for i in selected if i < 64)
nB = 44 - nA
print(f"Selected {nA} from A, {nB} from B")

# Now build reduced GRU
# Source weights
A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']; A_c = W['A_c']
B_W_ih = W['B_W_ih']; B_W_hh = W['B_W_hh']; B_b_ih = W['B_b_ih']; B_b_hh = W['B_b_hh']; B_V = W['B_V']; B_c = W['B_c']

# For each source, determine which of its units are kept and which removed
A_kept_local = [i for i in selected if i < 64]
B_kept_local = [i - 64 for i in selected if i >= 64]
A_removed_local = [i for i in range(64) if i not in A_kept_local]
B_removed_local = [i for i in range(64) if i not in B_kept_local]

print("A kept local:", A_kept_local)
print("B kept local:", B_kept_local)

# Compute affine maps using mean and covariance of states
# We need the mean and covariance of A states and B states separately.
A_flat = A_state.reshape(T_total, 64)
B_flat = B_state.reshape(T_total, 64)
mean_A = A_flat.mean(axis=0)
cov_A = np.cov(A_flat, rowvar=False) + ridge * np.eye(64)
mean_B = B_flat.mean(axis=0)
cov_B = np.cov(B_flat, rowvar=False) + ridge * np.eye(64)

def affine_from_cov(cov, mean, kept, removed):
    K = len(kept)
    R = len(removed)
    # P = cov[removed, kept] @ inv(cov[kept, kept])
    cov_KK = cov[np.ix_(kept, kept)]
    cov_RK = cov[np.ix_(removed, kept)]
    try:
        inv_cov_KK = np.linalg.inv(cov_KK)
    except np.linalg.LinAlgError:
        inv_cov_KK = np.linalg.pinv(cov_KK)
    P = cov_RK @ inv_cov_KK  # (R, K)
    q = mean[removed] - P @ mean[kept]
    return P, q

P_A, q_A = affine_from_cov(cov_A, mean_A, A_kept_local, A_removed_local)
P_B, q_B = affine_from_cov(cov_B, mean_B, B_kept_local, B_removed_local)

# Build reduced GRU for each source
def build_reduced_from_affine(W_ih, W_hh, b_ih, b_hh, V, c, kept, removed, P, q, scale=1.0):
    H = 64; K = len(kept)
    nW_ih = np.zeros((3*K, 8))
    nW_hh = np.zeros((3*K, K))
    nb_ih = np.zeros(3*K)
    nb_hh = np.zeros(3*K)
    for g in range(3):
        start = g*H; end = (g+1)*H
        W_ih_g = W_ih[start:end, :]
        W_hh_g = W_hh[start:end, :]
        b_ih_g = b_ih[start:end]
        b_hh_g = b_hh[start:end]
        nW_ih[g*K:(g+1)*K, :] = W_ih_g[kept, :]
        nb_ih[g*K:(g+1)*K] = b_ih_g[kept]
        W_hh_KK = W_hh_g[kept][:, kept]
        W_hh_KR = W_hh_g[kept][:, removed]
        nW_hh[g*K:(g+1)*K, :] = (W_hh_KK + W_hh_KR @ P) * scale
        nb_hh[g*K:(g+1)*K] = b_hh_g[kept] + W_hh_KR @ q
    nV = V[:, kept] + V[:, removed] @ P
    nc = c + V[:, removed] @ q
    return nW_ih, nW_hh, nb_ih, nb_hh, nV, nc

# Check spectral radius of reduced A and B with scale=1
def spectral_radius_zero(W_ih, W_hh, b_ih, b_hh):
    H = W_hh.shape[1]; h=np.zeros(H); x=np.zeros(8)
    def sig(x): return 1/(1+np.exp(-x))
    r = sig(W_ih[:H]@x + b_ih[:H] + W_hh[:H]@h + b_hh[:H])
    z = sig(W_ih[H:2*H]@x + b_ih[H:2*H] + W_hh[H:2*H]@h + b_hh[H:2*H])
    u = W_ih[2*H:]@x + b_ih[2*H:] + r*(W_hh[2*H:]@h + b_hh[2*H:])
    n = np.tanh(u)
    dr=r*(1-r); dz=z*(1-z); dn=1-n**2
    W_ir=W_ih[:H]; W_iz=W_ih[H:2*H]; W_in=W_ih[2*H:]
    W_hr=W_hh[:H]; W_hz=W_hh[H:2*H]; W_hn=W_hh[2*H:]; b_hn=b_hh[2*H:]
    dr_dh=dr[:,None]*W_hr; dz_dh=dz[:,None]*W_hz
    du_dh=r[:,None]*W_hn + (W_hn@h+b_hn)[:,None]*dr_dh
    dn_dh=dn[:,None]*du_dh
    A = -n[:,None]*dz_dh + (1-z)[:,None]*dn_dh + np.diag(z)
    return max(abs(np.linalg.eigvals(A)))

# First try without scaling
A_red_1 = build_reduced_from_affine(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_kept_local, A_removed_local, P_A, q_A, 1.0)
B_red_1 = build_reduced_from_affine(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_kept_local, B_removed_local, P_B, q_B, 1.0)

srA = spectral_radius_zero(A_red_1[0], A_red_1[1], A_red_1[2], A_red_1[3])
srB = spectral_radius_zero(B_red_1[0], B_red_1[1], B_red_1[2], B_red_1[3])
print(f"Spectral radius A: {srA:.4f}, B: {srB:.4f}")

# Scale to keep spectral radius < 1.05
scaleA = 1.0 if srA < 1.05 else 0.95 / srA
scaleB = 1.0 if srB < 1.05 else 0.95 / srB
print(f"Scaling A: {scaleA}, B: {scaleB}")

A_red = build_reduced_from_affine(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_kept_local, A_removed_local, P_A, q_A, scaleA)
B_red = build_reduced_from_affine(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_kept_local, B_removed_local, P_B, q_B, scaleB)

# Merge
H_new = nA + nB
W_ih_new = np.zeros((3*H_new, 8))
W_hh_new = np.zeros((3*H_new, H_new))
b_ih_new = np.zeros(3*H_new)
b_hh_new = np.zeros(3*H_new)
V_new = np.zeros((8, H_new))
c_new = np.zeros(8)

for g in range(3):
    # A part
    W_ih_new[g*H_new : g*H_new+nA, :] = A_red[0][g*nA:(g+1)*nA, :]
    b_ih_new[g*H_new : g*H_new+nA] = A_red[2][g*nA:(g+1)*nA]
    b_hh_new[g*H_new : g*H_new+nA] = A_red[3][g*nA:(g+1)*nA]
    W_hh_new[g*H_new : g*H_new+nA, :nA] = A_red[1][g*nA:(g+1)*nA, :]
    # B part
    W_ih_new[g*H_new+nA : g*H_new+H_new, :] = B_red[0][g*nB:(g+1)*nB, :]
    b_ih_new[g*H_new+nA : g*H_new+H_new] = B_red[2][g*nB:(g+1)*nB]
    b_hh_new[g*H_new+nA : g*H_new+H_new] = B_red[3][g*nB:(g+1)*nB]
    W_hh_new[g*H_new+nA : g*H_new+H_new, nA:] = B_red[1][g*nB:(g+1)*nB, :]

V_new[:4, :nA] = A_red[4]
V_new[4:, nA:] = B_red[4]
c_new[:4] = A_red[5]
c_new[4:] = B_red[5]

# Save
np.savez('/work/answer.npz',
         W_ih=W_ih_new, W_hh=W_hh_new,
         b_ih=b_ih_new, b_hh=b_hh_new,
         V=V_new, c=c_new)
print(f"Saved merged GRU with {nA} A units and {nB} B units.")
