# WHY: Generate /work/answer.npz directly from the purely weight-derived analytic cand_c12m construction, verify exact numerical identity with cand_c12m.npz, and validate all schema, dtype, finiteness, and magnitude constraints.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)
W2 = src["fc2_w"].astype(np.float64)
b2 = src["fc2_b"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]

# 1. Signal (9D) vs Bulk (119D) decomposition from SVD of fc1_w
U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig

h_blk_1 = P_blk @ np.ones(128); h_blk_1 /= np.linalg.norm(h_blk_1)
W2_sig = W2 @ P_sig
W2_blk = W2 @ P_blk
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)

m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s); v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s; v_C_D -= (v_C_D @ v_U_CD) * v_U_CD; v_C_D /= np.linalg.norm(v_C_D)

h_sig_1 = P_sig @ (W1 @ np.ones(128)); h_sig_1 /= np.linalg.norm(h_sig_1)
h_sig_pU = h_sig_1 - (h_sig_1 @ v_U_CD) * v_U_CD; h_sig_pU /= np.linalg.norm(h_sig_pU)
h_sig_cln = h_sig_pU - (h_sig_pU @ v_C_D) * v_C_D; h_sig_cln /= np.linalg.norm(h_sig_cln)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_cln])
P_within = P_sig - B3 @ B3.T

# 2. Purely weight-derived conservative P_within de-pull for absorbing classes A=[3,9]
def simplex_ratio(cls, oth3):
    d3 = np.linalg.norm(P_within @ (W2[cls] - W2[oth3].mean(0)))
    d2s = [np.linalg.norm(P_within @ (W2[s] - W2[[y for y in oth3 if y != s]].mean(0))) for s in oth3]
    return d3 / np.mean(d2s)

r_U_min = min(simplex_ratio(u, [x for x in U_all if x != u]) for u in U_all)
r_A = 0.5 * (simplex_ratio(9, S_cat) + simplex_ratio(3, S_dog))
gamma_cons = (r_U_min / r_A) - 1.0

dw9 = P_within @ (W2[9] - W2[S_cat].mean(0))
dw3 = P_within @ (W2[3] - W2[S_dog].mean(0))

W2_dep = W2.copy()
W2_dep[9] += gamma_cons * dw9
W2_dep[3] += gamma_cons * dw3

# 3. Coupled quadratic Voronoi law on ||W2_dep_sig_p1||^2 calibrated on healthy U_all
W2_dep_sig = W2_dep @ P_sig
W2_dep_sig_p1 = W2_dep_sig - np.outer(W2_dep_sig @ h_sig_1, h_sig_1)
x_all = np.sum(W2_dep_sig_p1**2, axis=1)
y_all = W2_blk @ h_blk_1
a_vor, b_vor = np.polyfit(x_all[U_all], y_all[U_all], 1)
res = y_all - (a_vor * x_all + b_vor)

sh_S = res[S_all].mean()
sh_A = res[A_all].mean()
f_S = (-sh_S) / (sh_A - sh_S)
f_A = 1.0 - f_S
base_cat = f_A * res[S_cat].mean() + f_S * res[9]
base_dog = f_A * res[S_dog].mean() + f_S * res[3]

d_b1 = np.zeros(12)
for c in G_cat:
    d_b1[c] = -(res[c] - base_cat)
for c in G_dog:
    d_b1[c] = -(res[c] - base_dog)

# 4. Exact 2-variable MMSE (Wiener) separation of S-only non-uniform bulk drift from shared Cat+Dog bulk
mS = W2_blk_no1[S_all].mean(0)
mA = W2_blk_no1[A_all].mean(0)
mU = W2_blk_no1[U_all].mean(0)
sigma2_pool = (
    np.sum((W2_blk_no1[S_all] - mS)**2)
    + np.sum((W2_blk_no1[A_all] - mA)**2)
    + np.sum((W2_blk_no1[U_all] - mU)**2)
) / (5.0 + 1.0 + 3.0)
vS_p = sigma2_pool / 6.0
vA_p = sigma2_pool / 2.0
C_est = max(0.0, float(mS @ mA))
D_est = max(0.0, float(np.sum(mS**2)) - vS_p - C_est)
c1, c2 = np.linalg.solve(np.array([[C_est + D_est + vS_p, C_est], [C_est, C_est + vA_p]]), np.array([D_est, 0.0]))
undo_nu_S = -(c1 * mS + c2 * mA)

# 5. Role-level signal-mean repair (h_sig_pU) and fc2_b repair + AdamW S>=0 sign theorem
gap_sig = (W2[A_all].mean(0) - W2[S_all].mean(0)) @ h_sig_pU
gap_b = b2[A_all].mean() - b2[S_all].mean()

dW2 = np.zeros_like(W2)
db2 = np.zeros_like(b2)
for s in S_all:
    dW2[s] = np.maximum(d_b1[s] * h_blk_1 + undo_nu_S + (f_S * gap_sig) * h_sig_pU, 0.0)
    db2[s] = f_S * gap_b
for a in A_all:
    dW2[a] = d_b1[a] * h_blk_1 - (f_A * gap_sig) * h_sig_pU
    db2[a] = -f_A * gap_b
dW2[9] += gamma_cons * dw9
dW2[3] += gamma_cons * dw3

U1_out = np.zeros((128, 12), dtype=np.float64)
V1_out = np.zeros((12, 129), dtype=np.float64)
U2_out = np.eye(12, dtype=np.float64)
V2_out = np.hstack([dW2, db2[:, None]]).astype(np.float64)

np.savez("/work/answer.npz", U1=U1_out, V1=V1_out, U2=U2_out, V2=V2_out)

# Strict verification against cand_c12m.npz and schema constraints
ans = np.load("/work/answer.npz")
ref = np.load("/work/cand_c12m.npz")
expected_shapes = {"U1": (128, 12), "V1": (12, 129), "U2": (12, 12), "V2": (12, 129)}
assert set(ans.files) == set(expected_shapes.keys()), f"Keys mismatch: {ans.files}"
for k, shp in expected_shapes.items():
    arr = ans[k]
    assert arr.shape == shp, f"{k} shape {arr.shape} != {shp}"
    assert arr.dtype == np.float64, f"{k} dtype {arr.dtype} != float64"
    assert np.all(np.isfinite(arr)), f"{k} non-finite"
    assert np.max(np.abs(arr)) <= 1e6, f"{k} max abs > 1e6"
    diff = np.max(np.abs(arr - ref[k]))
    assert diff == 0.0, f"{k} differs from cand_c12m by {diff}"
    print(f"OK {k}: shape={arr.shape}, dtype={arr.dtype}, max|x|={np.max(np.abs(arr)):.6f}, diff_vs_c12m={diff:.1e}")

print(f"\nSummary stats: ||dW2||={np.linalg.norm(dW2):.4f}, ||db2||={np.linalg.norm(db2):.4f}, ||dW2[U]||={np.linalg.norm(dW2[U_all]):.1e}, min(dW2[S])={dW2[S_all].min():.6f}, max|dW2|={np.max(np.abs(dW2)):.4f}")
