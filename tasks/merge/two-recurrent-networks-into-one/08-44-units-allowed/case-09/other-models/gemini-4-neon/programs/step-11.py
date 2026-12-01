# WHY: Analyze Pass 1 EXECUTE results to measure E_A, E_B, F_A, F_B of cand_v1 and diagnose error sources (L-readout vs S-propagation vs source L-block nonlinearity).
import numpy as np
from scipy import linalg

def sigmoid(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))

def get_split(prefix):
    W_hh = W[f'{prefix}_W_hh']
    W_ih = W[f'{prefix}_W_ih']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    H = 64
    tot_out = np.sqrt(np.sum(W_hh**2, axis=0) + np.sum(V**2, axis=0))
    S = np.where(tot_out < 20)[0]
    L = np.where(tot_out >= 20)[0]
    r_L = sigmoid(b_ih[L] + b_hh[L])
    z_L = sigmoid(b_ih[H+L] + b_hh[H+L])
    M_L = np.diag(z_L) + np.diag((1.0 - z_L) * r_L) @ W_hh[np.ix_(2*H+L, L)]
    B_L = np.diag(1.0 - z_L) @ W_ih[2*H+L]
    P = linalg.solve_discrete_lyapunov(M_L, B_L @ B_L.T)
    evals, evecs = np.linalg.eigh(P)
    U = evecs[:, np.argsort(evals)[::-1][:16]]
    return S, L, U, V, M_L, B_L

S_A, L_A, U_A, V_A, M_LA, B_LA = get_split('A')
S_B, L_B, U_B, V_B, M_LB, B_LB = get_split('B')

def ctrl_mat(M, Bm, steps=16):
    cols, cur = [], Bm
    for _ in range(steps):
        cols.append(cur)
        cur = M @ cur
    return np.hstack(cols)
T_AB = np.linalg.lstsq(
    ctrl_mat(U_A.T @ M_LA @ U_A, U_A.T @ B_LA).T,
    ctrl_mat(U_B.T @ M_LB @ U_B, U_B.T @ B_LB).T, rcond=None
)[0].T

p1 = np.load('/work/pass_1.npz')
cand = np.load('/work/cand_v1.npz')
yA = p1['A__outputs']          # (5, 256, 4)
yB = p1['B__outputs']          # (5, 256, 4)
yc = p1['cand_v1__outputs']    # (5, 256, 8)
hA = p1['A__state']            # (5, 256, 64)
hB = p1['B__state']            # (5, 256, 64)
hc = p1['cand_v1__state']      # (5, 256, 44)

def gate_metrics(y_true, y_hat, name):
    # All steps and final quarter (steps 193..256 -> indices 192..255)
    for label, sl in [('ALL (1..256)', slice(None)), ('Q4 (193..256)', slice(192, None))]:
        yt = y_true[:, sl, :]
        yh = y_hat[:, sl, :]
        ybar = yt.mean(axis=(0, 1), keepdims=True)
        num_i = np.sum((yh - yt)**2, axis=(1, 2))
        den_i = np.sum((yt - ybar)**2, axis=(1, 2))
        r_hat = np.sum(num_i) / np.sum(den_i)
        # Delta method 95% CI on ratio R = mean(num_i) / mean(den_i)
        n = len(num_i)
        m_num, m_den = num_i.mean(), den_i.mean()
        diff = (num_i - r_hat * den_i) / m_den
        var_r = np.var(diff, ddof=1) / n
        r_hi = r_hat + 1.96 * np.sqrt(var_r)
        print(f"  {name} {label:13s}: E={np.sqrt(r_hat):.5f}, CI95_hi={np.sqrt(r_hi):.5f} | "
              f"per-seq E={np.round(np.sqrt(num_i / den_i), 5)} | y_rms={np.sqrt(m_den / (yt.shape[1])):.4f}")

print("=== Candidate v1 Grading Metrics on 5 sequences ===")
gate_metrics(yA, yc[:, :, 0:4], "A")
gate_metrics(yB, yc[:, :, 4:8], "B")

# Decompose output error into L-part and S-part!
print("\n=== Error decomposition (L-block vs S-block) ===")
V_c = cand['V']
for nm, y_true, h_src, S_idx, L_idx, V_src, sl_y, sl_S in [
    ('A', yA, hA, S_A, L_A, V_A, slice(0,4), slice(14,30)),
    ('B', yB, hB, S_B, L_B, V_B, slice(4,8), slice(30,44)),
]:
    y_L_src = h_src[:, :, L_idx] @ V_src[:, L_idx].T
    y_S_src = h_src[:, :, S_idx] @ V_src[:, S_idx].T
    y_L_c   = hc[:, :, 0:14] @ V_c[sl_y, 0:14].T
    y_S_c   = hc[:, :, sl_S] @ V_c[sl_y, sl_S].T
    ybar = y_true.mean(axis=(0, 1), keepdims=True)
    denom = np.sqrt(np.mean(np.sum((y_true - ybar)**2, axis=-1)))
    err_L = np.sqrt(np.mean(np.sum((y_L_c - y_L_src)**2, axis=-1)))
    err_S = np.sqrt(np.mean(np.sum((y_S_c - y_S_src)**2, axis=-1)))
    err_tot = np.sqrt(np.mean(np.sum((yc[:, :, sl_y] - y_true)**2, axis=-1)))
    rms_L = np.sqrt(np.mean(np.sum((y_L_src - y_L_src.mean(axis=(0,1), keepdims=True))**2, axis=-1)))
    rms_S = np.sqrt(np.mean(np.sum((y_S_src - y_S_src.mean(axis=(0,1), keepdims=True))**2, axis=-1)))
    hS_err = np.sqrt(np.mean((hc[:, :, sl_S] - h_src[:, :, S_idx])**2, axis=(0, 1)))
    hS_rms = np.sqrt(np.mean(h_src[:, :, S_idx]**2, axis=(0, 1)))
    print(f"  {nm}: y_std={denom:.4f} (L_std={rms_L:.4f}, S_std={rms_S:.4f}) | "
          f"tot_err/y_std={err_tot/denom:.5f} | L_err/y_std={err_L/denom:.5f} | S_err/y_std={err_S/denom:.5f}")
    print(f"     L_err/L_rms={err_L/rms_L:.5f} | max unit hS rel err={np.max(hS_err/hS_rms):.5f}, median={np.median(hS_err/hS_rms):.5f}")
    # Also check Q4
    ybar_q4 = y_true[:, 192:, :].mean(axis=(0,1), keepdims=True)
    denom_q4 = np.sqrt(np.mean(np.sum((y_true[:, 192:, :] - ybar_q4)**2, axis=-1)))
    err_L_q4 = np.sqrt(np.mean(np.sum((y_L_c[:, 192:, :] - y_L_src[:, 192:, :])**2, axis=-1)))
    err_S_q4 = np.sqrt(np.mean(np.sum((y_S_c[:, 192:, :] - y_S_src[:, 192:, :])**2, axis=-1)))
    print(f"     Q4: L_err/y_std={err_L_q4/denom_q4:.5f} | S_err/y_std={err_S_q4/denom_q4:.5f}")

# Check nonlinearity of original A and B L-blocks from EXECUTE states!
print("\n=== Source L-block nonlinearity check (from EXECUTE states only) ===")
hLA = hA[:, :, L_A]  # (5, 256, 48)
hLB = hB[:, :, L_B]  # (5, 256, 50)
uA = hLA @ U_A       # (5, 256, 16)
uB = hLB @ U_B       # (5, 256, 16)
orthA = hLA - uA @ U_A.T
orthB = hLB - uB @ U_B.T
print(f"  max|hLA|={np.max(np.abs(hLA)):.5f}, ||orthA||/||hLA|| = {np.linalg.norm(orthA)/np.linalg.norm(hLA):.5e}")
print(f"  max|hLB|={np.max(np.abs(hLB)):.5f}, ||orthB||/||hLB|| = {np.linalg.norm(orthB)/np.linalg.norm(hLB):.5e}")
# Check how well V_A[:, L_A] @ orthA and V_B[:, L_B] @ orthB contribute to output!
yA_orth = orthA @ V_A[:, L_A].T
yB_orth = orthB @ V_B[:, L_B].T
print(f"  ||V_A orthA|| rms = {np.sqrt(np.mean(np.sum(yA_orth**2, axis=-1))):.5e}")
print(f"  ||V_B orthB|| rms = {np.sqrt(np.mean(np.sum(yB_orth**2, axis=-1))):.5e}")
# Compare T_AB @ uA vs uB directly!
uB_from_A = uA @ T_AB.T
print(f"  ||T_AB uA - uB|| / ||uB|| = {np.linalg.norm(uB_from_A - uB) / np.linalg.norm(uB):.5e}")
# Check scale of candidate's 14 L units!
print(f"  cand_v1 L units: max|hc_L| = {np.max(np.abs(hc[:, :, :14])):.5e}, rms per unit = {np.round(np.sqrt(np.mean(hc[:,:,:14]**2, axis=(0,1)))*1e4, 3)} x 1e-4")
