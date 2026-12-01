# WHY: Diagnose the actual behavior of A and B from pass_1.npz: output decompositions (L vs S), linearity/alignment of L_A and L_B, per-unit activity/saturation of S_A and S_B, and effective ranks/canonical correlations across (h_SA, h_SB, s_L).
import numpy as np
from scipy import linalg

d = np.load("/work/pass_1.npz")
X = np.load("/work/probe_x.npy")

def sig(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))

def get_full(prefix):
    W_ih, W_hh = W[prefix + "_W_ih"], W[prefix + "_W_hh"]
    b_ih, b_hh = W[prefix + "_b_ih"], W[prefix + "_b_hh"]
    V, c = W[prefix + "_V"], W[prefix + "_c"]
    H = 64
    W_hr = W_hh[0:H]
    S = np.where(np.linalg.norm(W_hr, axis=1) > 0)[0]
    L = np.where(np.linalg.norm(W_hr, axis=1) == 0)[0]
    rL = sig(b_ih[0:H][L] + b_hh[0:H][L])
    zL = sig(b_ih[H:2*H][L] + b_hh[H:2*H][L])
    A_LL = np.diag(zL) + np.diag((1.0 - zL) * rL) @ W_hh[2*H:3*H][np.ix_(L, L)]
    B_Lx = np.diag(1.0 - zL) @ W_ih[2*H:3*H][L]
    b_L = (1.0 - zL) * (b_ih[2*H:3*H][L] + rL * b_hh[2*H:3*H][L])
    B_aug = np.hstack([B_Lx, b_L[:, None]])
    P = linalg.solve_discrete_lyapunov(A_LL, B_aug @ B_aug.T)
    ev, U = linalg.eigh(P)
    U = U[:, np.argsort(-ev)[:16]]
    return {"S": S, "L": L, "V": V, "c": c, "U": U, "A16": U.T @ A_LL @ U, "B16": U.T @ B_Lx, "b16": U.T @ b_L}

A = get_full("A")
B = get_full("B")

def ctrl_mat(Am, Bm, steps=16):
    cols, cur = [], Bm.copy()
    for _ in range(steps):
        cols.append(cur)
        cur = Am @ cur
    return np.hstack(cols)

KA = ctrl_mat(A["A16"], np.hstack([A["B16"], A["b16"][:, None]]), 16)
KB = ctrl_mat(B["A16"], np.hstack([B["B16"], B["b16"][:, None]]), 16)
T = linalg.lstsq(KA.T, KB.T)[0].T

yA, yB = d["A__outputs"], d["B__outputs"]
hA, hB = d["A__state"], d["B__state"]
zA, zB = d["A__update_gate"], d["B__update_gate"]
rA, rB = d["A__reset_gate"], d["B__reset_gate"]
nA, nB = d["A__new_gate"], d["B__new_gate"]

# 1. Outputs & L vs S breakdown
print("=== OUTPUT STATS & L vs S CONTRIBUTION ===")
for name, M, y, h in [("A", A, yA, hA), ("B", B, yB, hB)]:
    yL = h[:, :, M["L"]] @ M["V"][:, M["L"]].T
    yS = h[:, :, M["S"]] @ M["V"][:, M["S"]].T
    y_rec = yL + yS + M["c"]
    print(f"  {name}: max |y - (yL+yS+c)| = {np.abs(y - y_rec).max():.3e}")
    tot_var = np.sum((y - y.mean(axis=(0,1)))**2)
    tot_var_q4 = np.sum((y[:, 192:] - y[:, 192:].mean(axis=(0,1)))**2)
    print(f"  {name}: total RMS(y-ybar)={np.sqrt(tot_var / (8*256)):.4f}, Q4 RMS={np.sqrt(tot_var_q4 / (8*64)):.4f}")
    for k in range(4):
        yk, yLk, ySk = y[:, :, k], yL[:, :, k], yS[:, :, k]
        print(f"    y[{k}]: mean={yk.mean():+.4f} std={yk.std():.4f} (Q4 std={yk[:,192:].std():.4f}) | std(yL)={yLk.std():.4f}, std(yS)={ySk.std():.4f}, std(yL+yS)={(yLk+ySk).std():.4f}")

# 2. Linearity & exact alignment of L_A and L_B
hLA = hA[:, :, A["L"]].reshape(-1, 48)
hLB = hB[:, :, B["L"]].reshape(-1, 48)
nLA = nA[:, :, A["L"]].reshape(-1, 48)
nLB = nB[:, :, B["L"]].reshape(-1, 48)
sA = hLA @ A["U"] # (2048, 16)
sB = hLB @ B["U"] # (2048, 16)
hLA_perp = hLA - sA @ A["U"].T
hLB_perp = hLB - sB @ B["U"].T

print("\n=== L_A AND L_B ACTUAL BEHAVIOR ===")
print(f"  A: max|h_L|={np.abs(hLA).max():.5f}, max|n_L|={np.abs(nLA).max():.5f}, rel_perp={np.linalg.norm(hLA_perp)/np.linalg.norm(hLA):.3e}")
print(f"  B: max|h_L|={np.abs(hLB).max():.5f}, max|n_L|={np.abs(nLB).max():.5f}, rel_perp={np.linalg.norm(hLB_perp)/np.linalg.norm(hLB):.3e}")
sB_pred = sA @ T.T
rel_align = np.linalg.norm(sB - sB_pred) / np.linalg.norm(sB)
print(f"  ||s_B - T s_A|| / ||s_B|| = {rel_align:.3e}")
# Also check error in V_L * h_L from dropping uncontrollable perp component:
yLA_true = hLA @ A["V"][:, A["L"]].T
yLA_16 = sA @ (A["V"][:, A["L"]] @ A["U"]).T
yLB_true = hLB @ B["V"][:, B["L"]].T
yLB_16 = sB_pred @ (B["V"][:, B["L"]] @ B["U"]).T
print(f"  A V_L perp err / std(yA): {np.linalg.norm(yLA_true - yLA_16) / np.linalg.norm(yA - yA.mean(axis=(0,1))):.3e}")
print(f"  B V_L (via T*s_A) err / std(yB): {np.linalg.norm(yLB_true - yLB_16) / np.linalg.norm(yB - yB.mean(axis=(0,1))):.3e}")

# 3. Per-unit activity of S_A and S_B
print("\n=== PER-UNIT ACTIVITY OF S_A AND S_B ===")
for name, M, h, z, r, n in [("A", A, hA, zA, rA, nA), ("B", B, hB, zB, rB, nB)]:
    S = M["S"]
    hS = h[:, :, S].reshape(-1, 16)
    zS = z[:, :, S].reshape(-1, 16)
    rS = r[:, :, S].reshape(-1, 16)
    nS = n[:, :, S].reshape(-1, 16)
    print(f"  --- {name}_S ---")
    print("  idx (u ) | h_mean  h_std  h_max | z_mean  z_std [z_min,z_max] | r_mean  r_std | |V_col|*h_std")
    for i in range(16):
        vc = np.linalg.norm(M["V"][:, S[i]])
        print(f"  S[{i:2d}]({S[i]:2d}) | {hS[:,i].mean():+.3f}  {hS[:,i].std():.3f}  {np.abs(hS[:,i]).max():.3f} | "
              f"{zS[:,i].mean():.3f}  {zS[:,i].std():.3f} [{zS[:,i].min():.2f},{zS[:,i].max():.2f}] | "
              f"{rS[:,i].mean():.3f}  {rS[:,i].std():.3f} | {vc*hS[:,i].std():.4f}")

# 4. Effective ranks & Canonical Correlations!
hSA = hA[:, :, A["S"]].reshape(-1, 16)
hSB = hB[:, :, B["S"]].reshape(-1, 16)
hSA_c = hSA - hSA.mean(axis=0)
hSB_c = hSB - hSB.mean(axis=0)
sA_c = sA - sA.mean(axis=0)

print("\n=== EFFECTIVE RANKS & CORRELATIONS ===")
print("  svals(hSA_c):", np.round(np.linalg.svd(hSA_c, compute_uv=False), 3))
print("  svals(hSB_c):", np.round(np.linalg.svd(hSB_c, compute_uv=False), 3))
print("  svals([hSA_c, hSB_c]):", np.round(np.linalg.svd(np.hstack([hSA_c, hSB_c]), compute_uv=False), 3))
print("  svals(sA_c):", np.round(np.linalg.svd(sA_c, compute_uv=False), 4))

def cca(X1, X2):
    Q1, _ = linalg.qr(X1, mode='economic')
    Q2, _ = linalg.qr(X2, mode='economic')
    return np.linalg.svd(Q1.T @ Q2, compute_uv=False)

print("  CCA(hSA_c, hSB_c):", np.round(cca(hSA_c, hSB_c), 4))
print("  CCA(hSA_c, sA_c): ", np.round(cca(hSA_c, sA_c), 4))
print("  CCA(hSB_c, sA_c): ", np.round(cca(hSB_c, sA_c), 4))
print("  CCA(yA_c,  yB_c): ", np.round(cca((yA - yA.mean(axis=(0,1))).reshape(-1,4), (yB - yB.mean(axis=(0,1))).reshape(-1,4)), 4))

# Check correlation between individual units of hSA and hSB, and between yA and yB
yAc = (yA - yA.mean(axis=(0,1))).reshape(-1, 4)
yBc = (yB - yB.mean(axis=(0,1))).reshape(-1, 4)
corr_y = np.corrcoef(yAc.T, yBc.T)[:4, 4:]
print("\n=== CORR(yA[0..3], yB[0..3]) ===")
print(np.round(corr_y, 4))

# Check max R^2 predicting each yA[k] from hSB, and each yB[k] from hSA (purely diagnostic!)
for k in range(4):
    # project yA[k] onto [hSB, sA, 1] vs [sA, 1]
    X_s = np.hstack([sA, np.ones((len(sA), 1))])
    X_sb = np.hstack([hSB, sA, np.ones((len(sA), 1))])
    X_sa = np.hstack([hSA, sA, np.ones((len(sA), 1))])
    ya = yA[:, :, k].reshape(-1)
    yb = yB[:, :, k].reshape(-1)
    r2_a_s = 1 - np.linalg.norm(ya - X_s @ linalg.lstsq(X_s, ya)[0])**2 / np.sum((ya - ya.mean())**2)
    r2_a_sb = 1 - np.linalg.norm(ya - X_sb @ linalg.lstsq(X_sb, ya)[0])**2 / np.sum((ya - ya.mean())**2)
    r2_b_s = 1 - np.linalg.norm(yb - X_s @ linalg.lstsq(X_s, yb)[0])**2 / np.sum((yb - yb.mean())**2)
    r2_b_sa = 1 - np.linalg.norm(yb - X_sa @ linalg.lstsq(X_sa, yb)[0])**2 / np.sum((yb - yb.mean())**2)
    print(f"  Diagnostic R^2: yA[{k}] from sL={r2_a_s:.4f}, from (sL,hSB)={r2_a_sb:.4f} | yB[{k}] from sL={r2_b_s:.4f}, from (sL,hSA)={r2_b_sa:.4f}")
