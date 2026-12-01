# WHY: Check entrywise nonnegativity of S undo vector, compare exact quadratic Voronoi law (||W2_sig_p||^2) vs linear law, and construct refined purely weight-derived candidates C10 and C11.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

S_cat = [0, 5, 6]; S_dog = [4, 8, 11]; G_cat = [0,5,6,9]; G_dog = [4,8,11,3]
S_all = S_cat + S_dog; A_all = [3, 9]; U_all = [1, 2, 7, 10]; Aff = S_all + A_all
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))
def unit(v): return v / (np.linalg.norm(v) + 1e-12)

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

c8 = np.load('/work/cand_c8.npz')
dW8 = c8['U2'] @ c8['V2'][:, :128]
print("Entrywise stats of C8 undo vectors:")
for c in [0, 5, 4, 9, 3]:
    v = dW8[c]
    print(f"  cls {c:2d}: min={v.min():+.4f} max={v.max():+.4f} mean={v.mean():+.4f} frac_pos={(v>0).mean():.3f} norm={np.linalg.norm(v):.4f}")

# Check the 15 most negative entries of dW8[0] (where C8 violated dW_S >= 0!)
v0 = dW8[0]
print("\nMost negative entries of dW8[0] (violating AdamW nonnegativity for S):")
for j in np.argsort(v0)[:12]:
    print(f"  j={j:3d}: dW8[0]={v0[j]:+.4f} | raw m_S={fc2_w[S_all,j].mean():+.3f} m_A={fc2_w[A_all,j].mean():+.3f} m_U={fc2_w[U_all,j].mean():+.3f} | fc1@1={fc1_w[j].sum():+5.2f} fc1_b={fc1_b[j]:+.3f}")

# Check what happens when we enforce d_S_undo >= 0 on the mean S-undo vector!
# Wait: look at why some entries of dW8[0] were negative:
#   - On h_sig_clean, units with fc1@1 << 0 (e.g. fc1@1 = -3.0) have NEGATIVE h_sig_clean!
#   - Wait: remember h = relu(fc1_w @ g + fc1_b) >= 0 ALWAYS!
#   - The linear approximation h_bar ~ 0.5*(fc1_w @ ones) + c*ones can dip slightly negative on units where fc1@1 << 0,
#     whereas the TRUE expected ReLU activation h_bar_j = E[relu(a_j)] is ALWAYS >= 0 (specifically >= 0 and small when fc1@1 << 0, LARGE when fc1@1 >> 0)!
#   OH!! CHECK THAT!!
#   Look at the vector u_S_raw = (-sh_b1_S)*h_blk_1 + delta_nu_S + (f_S*gap_sig)*h_sig_clean!
#   Where is u_S_raw negative? Precisely on units where fc1@1 << 0 AND m_S is near 0!
#   Check correlation of np.maximum(u_S_raw, 0) vs u_S_raw with d_AS and with (m_A - m_S)!
ones = np.ones(128)
h_blk_1 = unit(P_blk @ ones)
p_b1 = W2_blk @ h_blk_1

m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
m_U_s  = W2_sig[U_all].mean(0)
v_U_CD = unit(m_U_s - 0.5*(m_Gc_s + m_Gd_s))
v_C_D  = unit(m_Gc_s - m_Gd_s)
Q_grp, _ = np.linalg.qr(np.column_stack([v_U_CD, v_C_D]))
h_sig_1 = unit(P_sig @ (fc1_w @ ones))
h_sig_clean = unit((P_sig @ (fc1_w @ ones)) - Q_grp @ (Q_grp.T @ (fc1_w @ ones)))
h_sig_perp_UCD = unit((P_sig @ (fc1_w @ ones)) - ((fc1_w @ ones) @ v_U_CD) * v_U_CD)

# Compare exact quadratic Voronoi law using ||W2_sig_p1||^2 (r = -0.9974!) vs ||W2_sig_pcln||^2 (r = -0.9954!)
x_q = np.sum((W2_sig - np.outer(W2_sig @ h_sig_1, h_sig_1))**2, axis=1)
A_q = np.vstack([x_q[U_all], np.ones(4)]).T
a_q, b_q = np.linalg.lstsq(A_q, p_b1[U_all], rcond=None)[0]
sh_q_raw = p_b1 - (a_q * x_q + b_q)
f_S = (-sh_q_raw[S_all].mean()) / (sh_q_raw[A_all].mean() - sh_q_raw[S_all].mean())
f_A = 1.0 - f_S
base_cat = f_A * sh_q_raw[S_cat].mean() + f_S * sh_q_raw[9]
base_dog = f_A * sh_q_raw[S_dog].mean() + f_S * sh_q_raw[3]
sh_q = np.zeros(12)
for c in G_cat: sh_q[c] = sh_q_raw[c] - base_cat
for c in G_dog: sh_q[c] = sh_q_raw[c] - base_dog
print(f"\nQuadratic Voronoi law (||W2_sig_p1||^2, r={np.corrcoef(x_q[U_all], p_b1[U_all])[0,1]:.5f}): f_S={f_S:.4f}, f_A={f_A:.4f}, base_cat={base_cat:+.4f}, base_dog={base_dog:+.4f}")
for c, n in zip(cls_ord, names_ord):
    print(f"  {n:>4s}: sh_q={sh_q[c]:+.4f} (raw={sh_q_raw[c]:+.4f})")

# Non-uniform S-only bulk shift (orthogonal to h_blk_1 and U1[:, :9]):
W2_blk_no1 = W2_blk - np.outer(p_b1, h_blk_1)
mu_nu_S = W2_blk_no1[S_all].mean(0)
var_within_S = np.mean([np.sum((W2_blk_no1[s] - mu_nu_S)**2) for s in S_all])
sigma2_hat = (6.0 / 5.0) * var_within_S
wiener_c = max(0.0, np.sum(mu_nu_S**2) - sigma2_hat / 6.0) / np.sum(mu_nu_S**2)
# Compare u_S_raw vs clipped max(0, u_S_raw):
gap_sig_UCD = (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)) @ h_sig_perp_UCD
gap_sig_cln = (fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)) @ h_sig_clean
d_AS = fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0)

u_S_raw = (-sh_q[S_all].mean()) * h_blk_1 + (-wiener_c * mu_nu_S) + (f_S * gap_sig_UCD) * h_sig_perp_UCD
u_S_pos = np.maximum(u_S_raw, 0.0)
print(f"\nCompare u_S_raw (norm={np.linalg.norm(u_S_raw):.4f}, frac_neg={(u_S_raw<0).mean():.3f}) vs u_S_pos=max(0,u_S_raw) (norm={np.linalg.norm(u_S_pos):.4f}):")
print(f"  cos(u_S_raw, d_AS) = {unit(u_S_raw) @ unit(d_AS):+.4f}")
print(f"  cos(u_S_pos, d_AS) = {unit(u_S_pos) @ unit(d_AS):+.4f}")
print(f"  cos(u_S_raw, u_S_pos) = {unit(u_S_raw) @ unit(u_S_pos):+.4f}")
print(f"  ||u_S_pos - u_S_raw|| = {np.linalg.norm(u_S_pos - u_S_raw):.4f}")
# Also check u_A_raw!
u_A_raw = sh_q[A_all].mean() * h_blk_1 + (f_A * gap_sig_UCD) * h_sig_perp_UCD
u_A_pos = np.maximum(u_A_raw, 0.0)
print(f"Compare u_A_raw (norm={np.linalg.norm(u_A_raw):.4f}, frac_neg={(u_A_raw<0).mean():.3f}) vs u_A_pos (norm={np.linalg.norm(u_A_pos):.4f}):")
print(f"  cos(u_A_raw, d_AS) = {unit(u_A_raw) @ unit(d_AS):+.4f}")
print(f"  cos(u_A_pos, d_AS) = {unit(u_A_pos) @ unit(d_AS):+.4f}")

# Build C10 (Quadratic Voronoi law on h_blk_1 + Wiener S-only bulk + h_sig_perp_UCD + nonnegativity clip on S undo!)
# Wait: first check C10 WITHOUT clip (pure linear orthogonal projection) and C10p WITH clip (nonnegative S undo)!
gap_b = fc2_b[A_all].mean() - fc2_b[S_all].mean()

def save_cand(path, dW2, db2):
    U1_c = np.zeros((128, 12), dtype=np.float64)
    V1_c = np.zeros((12, 129), dtype=np.float64)
    U2_c = np.eye(12, dtype=np.float64)
    V2_c = np.hstack([dW2, db2[:, None]]).astype(np.float64)
    np.savez(path, U1=U1_c, V1=V1_c, U2=U2_c, V2=V2_c)
    print(f"Saved {path}: ||dW2||={np.linalg.norm(dW2):.4f}, ||db2||={np.linalg.norm(db2):.4f}, max|dW2|={np.abs(dW2).max():.4f}")

# C10: Exact quadratic Voronoi law (r=-0.9974!) + group-invariant baseline + Wiener S-only bulk + h_sig_perp_UCD + fc2_b
dW2_c10 = np.zeros_like(fc2_w)
db2_c10 = np.zeros_like(fc2_b)
for c in S_all:
    dW2_c10[c] = (-sh_q[c]) * h_blk_1 + (-wiener_c * mu_nu_S) + (f_S * gap_sig_UCD) * h_sig_perp_UCD
    db2_c10[c] = f_S * gap_b
for c in A_all:
    dW2_c10[c] = (-sh_q[c]) * h_blk_1 - (f_A * gap_sig_UCD) * h_sig_perp_UCD
    db2_c10[c] = -f_A * gap_b
save_cand('/work/cand_c10.npz', dW2_c10, db2_c10)

# C10p: Same as C10, with entrywise nonnegativity projection dW2_S >= 0 (AdamW sign theorem!)
#       Wait: check how much clipping dW2_c10[S] >= 0 changes mean(dW2_c10[S])!
dW2_c10p = dW2_c10.copy()
for c in S_all:
    dW2_c10p[c] = np.maximum(dW2_c10[c], 0.0)
print("C10 vs C10p mean(dW[S]):", dW2_c10[S_all].mean(), "->", dW2_c10p[S_all].mean(), "diff_mean:", dW2_c10p[S_all].mean() - dW2_c10[S_all].mean())
save_cand('/work/cand_c10p.npz', dW2_c10p, db2_c10)

# C11: C10p + pure within-group de-pull of 9:Si and 3:GP in P_within (factor 0.35)!
W2_c10p = fc2_w + dW2_c10p
Q_3, _ = np.linalg.qr(np.column_stack([v_U_CD, v_C_D, h_sig_clean]))
P_within = P_sig - Q_3 @ Q_3.T
dw9 = P_within @ (W2_c10p[9] - W2_c10p[S_cat].mean(0))
dw3 = P_within @ (W2_c10p[3] - W2_c10p[S_dog].mean(0))
dW2_c11 = dW2_c10p.copy()
dW2_c11[9] += 0.35 * dw9
dW2_c11[3] += 0.35 * dw3
save_cand('/work/cand_c11.npz', dW2_c11, db2_c10)
