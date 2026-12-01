# WHY: Pure weight-space investigation of (1) structural fc1/conv6 origin of mu_nu_S and d_AS, (2) units where dW2_c10p[A] > 0, (3) quadratic Voronoi law residuals after Component 3, and (4) exact P_within shrinkage ratio for 9:Si and 3:GP.
import numpy as np

src = np.load("/work/_public.npz")
W1 = src["fc1_w"].astype(np.float64)   # (128, 128)
b1 = src["fc1_b"].astype(np.float64)   # (128,)
W2 = src["fc2_w"].astype(np.float64)   # (12, 128)
b2 = src["fc2_b"].astype(np.float64)   # (12,)
Wc6 = src["conv6_w"].astype(np.float64) # check shape
bc6 = src["conv6_b"].astype(np.float64)

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
NAMES = ["0:Bi", "1:Bo", "2:BS", "3:GP", "4:Ha", "5:Pe", "6:Ra", "7:RB", "8:Sa", "9:Si", "10:Sp", "11:Wh"]

U1, s1, Vt1 = np.linalg.svd(W1, full_matrices=True)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = np.eye(128) - P_sig

h_blk_1 = P_blk @ np.ones(128); h_blk_1 /= np.linalg.norm(h_blk_1)
W2_sig = W2 @ P_sig
W2_blk = W2 @ P_blk
W2_blk_no1 = W2_blk - np.outer(W2_blk @ h_blk_1, h_blk_1)

d_AS = W2[A_all].mean(0) - W2[S_all].mean(0)
d_AS_blk = P_blk @ d_AS
d_AS_sig = P_sig @ d_AS
d_AS_blk_no1 = d_AS_blk - (d_AS_blk @ h_blk_1) * h_blk_1

mu_nu_S = W2_blk_no1[S_all].mean(0)
mu_nu_A = W2_blk_no1[A_all].mean(0)
mu_nu_U = W2_blk_no1[U_all].mean(0)
h_nu_S = -mu_nu_S / np.linalg.norm(mu_nu_S)

# Structural fc1/conv6 vectors (per hidden unit j=0..127)
row_norm_W1 = np.linalg.norm(W1, axis=1)
row_sig_norm_W1 = np.linalg.norm(U1[:, :9] * s1[:9], axis=1)
row_blk_norm_W1 = np.linalg.norm(U1[:, 9:] * s1[9:], axis=1)
w1_ones = W1 @ np.ones(128)
w1_bc6 = W1 @ bc6
# Pure analytic Gaussian-ReLU expectation proxy: E[ReLU(N(mu, sig^2))] = sig*phi(mu/sig) + mu*Phi(mu/sig)
# Here use purely structural row moments (NO inputs!): mu_0 = b1, sig_0 = row_norm_W1 (and also with w1_ones)
from math import erf, sqrt, exp, pi
def relu_gauss_mean(mu, sig):
    z = mu / np.maximum(sig, 1e-12)
    phi = np.exp(-0.5 * z**2) / sqrt(2 * pi)
    Phi = 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0)))
    return sig * phi + mu * Phi

# Structural proxies for E[h_j]
proxies = {
    "ones": np.ones(128),
    "b1": b1,
    "row_norm_W1": row_norm_W1,
    "row_sig_norm_W1": row_sig_norm_W1,
    "row_blk_norm_W1": row_blk_norm_W1,
    "w1_ones": w1_ones,
    "w1_pos_sum": np.maximum(W1, 0).sum(1),
    "w1_neg_sum": np.minimum(W1, 0).sum(1),
    "w1_bc6": w1_bc6,
    "E_relu(b1, row_norm)": relu_gauss_mean(b1, row_norm_W1),
    "E_relu(w1_ones+b1, row_norm)": relu_gauss_mean(w1_ones + b1, row_norm_W1),
    "E_relu(0.5*w1_ones+b1, row_sig)": relu_gauss_mean(0.5 * w1_ones + b1, row_sig_norm_W1),
    "E_relu(w1_ones+b1, row_sig)": relu_gauss_mean(w1_ones + b1, row_sig_norm_W1),
    "E_relu(2*w1_ones+b1, row_sig)": relu_gauss_mean(2.0 * w1_ones + b1, row_sig_norm_W1),
    "E_relu(w1_ones/sqrt(128)+b1, row_sig)": relu_gauss_mean(w1_ones / sqrt(128) + b1, row_sig_norm_W1),
}

def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float((a @ b) / (na * nb)) if na > 1e-12 and nb > 1e-12 else 0.0

print("=== Alignment of pure-weight structural fc1 proxies with d_AS, d_AS_sig, d_AS_blk, h_nu_S, d_AS_blk_no1 ===")
print(f"{'proxy':38s} | {'full':>7s} | {'sig':>7s} | {'blk':>7s} | {'blk_no1':>7s} | {'h_nu_S':>7s}")
for k, v in proxies.items():
    vs = P_sig @ v
    vb = P_blk @ v
    vbn = vb - (vb @ h_blk_1) * h_blk_1
    print(f"{k:38s} | {cos(v, d_AS):+7.4f} | {cos(vs, d_AS_sig):+7.4f} | {cos(vb, d_AS_blk):+7.4f} | {cos(vbn, d_AS_blk_no1):+7.4f} | {cos(vbn, h_nu_S):+7.4f}")

# Check top-10 units of h_nu_S and their fc1 structural stats!
print("\n=== Top 12 units of h_nu_S (largest +h_nu_S, i.e., most negative in W2_blk_no1[S]) ===")
top_nu = np.argsort(h_nu_S)[::-1][:12]
for j in top_nu:
    print(f"  j={j:3d}: h_nu_S={h_nu_S[j]:+.3f} | W2_S={W2[S_all,j].mean():+.3f} W2_A={W2[A_all,j].mean():+.3f} W2_U={W2[U_all,j].mean():+.3f} | b1={b1[j]:+.3f} ||w1||={row_norm_W1[j]:.2f} ||w1_s||={row_sig_norm_W1[j]:.2f} w1@1={w1_ones[j]:+.2f}")

# Also inspect bottom 8 units of h_nu_S (negative h_nu_S -> W2_blk_no1[S] positive!)
print("\n=== Bottom 8 units of h_nu_S (most negative h_nu_S -> W2_blk_no1[S] positive) ===")
bot_nu = np.argsort(h_nu_S)[:8]
for j in bot_nu:
    print(f"  j={j:3d}: h_nu_S={h_nu_S[j]:+.3f} | W2_S={W2[S_all,j].mean():+.3f} W2_A={W2[A_all,j].mean():+.3f} W2_U={W2[U_all,j].mean():+.3f} | b1={b1[j]:+.3f} ||w1||={row_norm_W1[j]:.2f} ||w1_s||={row_sig_norm_W1[j]:.2f} w1@1={w1_ones[j]:+.2f}")

# Check where dW2_c10p[A] > 0!
c10p = np.load("/work/cand_c10p.npz")
dW2_10p = c10p["U2"] @ c10p["V2"][:, :128]
print("\n=== Units where dW2_c10p[9] > 0 or dW2_c10p[3] > 0 ===")
pos_idx = np.where((dW2_10p[9] > 1e-6) | (dW2_10p[3] > 1e-6))[0]
print(f"Count: {len(pos_idx)} units")
for j in pos_idx:
    print(f"  j={j:3d}: dW9={dW2_10p[9,j]:+.4f} dW3={dW2_10p[3,j]:+.4f} dWS={dW2_10p[S_all,j].mean():+.4f} | h_blk_1={h_blk_1[j]:+.3f} w1@1={w1_ones[j]:+.2f} b1={b1[j]:+.3f} | raw W2 S={W2[S_all,j].mean():+.3f} A={W2[A_all,j].mean():+.3f} U={W2[U_all,j].mean():+.3f}")

# Check exact 6D P_within (with h_sig_1_w1!) for ALL 12 breeds
m_U_s = W2_sig[U_all].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
v_U_CD = m_U_s - 0.5 * (m_Gc_s + m_Gd_s); v_U_CD /= np.linalg.norm(v_U_CD)
v_C_D = m_Gc_s - m_Gd_s; v_C_D -= (v_C_D @ v_U_CD) * v_U_CD; v_C_D /= np.linalg.norm(v_C_D)
h_sig_1 = P_sig @ w1_ones; h_sig_1 /= np.linalg.norm(h_sig_1)
h_sig_pU = h_sig_1 - (h_sig_1 @ v_U_CD) * v_U_CD; h_sig_pU /= np.linalg.norm(h_sig_pU)
h_sig_cln = h_sig_pU - (h_sig_pU @ v_C_D) * v_C_D; h_sig_cln /= np.linalg.norm(h_sig_cln)
B3 = np.column_stack([v_U_CD, v_C_D, h_sig_cln])
P_within = P_sig - B3 @ B3.T

print("\n=== Exact 6D P_within (using h_sig_1 = P_sig @ W1 @ 1) norms for all 12 classes ===")
for gname, grp in [("G_cat", G_cat), ("G_dog", G_dog), ("U", U_all)]:
    print(f" {gname}:")
    for c in grp:
        oth = [x for x in grp if x != c]
        d = P_within @ (W2[c] - W2[oth].mean(0))
        wc = P_within @ W2[c]
        wo = P_within @ W2[oth].mean(0)
        print(f"   {NAMES[c]}: ||w-oth3||={np.linalg.norm(d):.4f}  ||P_w w||={np.linalg.norm(wc):.4f}  cos(w,oth3)={cos(wc, wo):+.4f}")

# Check quadratic Voronoi law using W2_sig AFTER removing h_sig_pU!
W2_sig_clean = W2_sig - np.outer(W2_sig @ h_sig_pU, h_sig_pU)
x_u = np.sum(W2_sig_clean[U_all]**2, axis=1)
y_u = W2_blk[U_all] @ h_blk_1
a, b = np.polyfit(x_u, y_u, 1)
pred_all = a * np.sum(W2_sig_clean**2, axis=1) + b
res = (W2_blk @ h_blk_1) - pred_all
r_u = np.corrcoef(x_u, y_u)[0, 1]
rmse_u = np.sqrt(np.mean(res[U_all]**2))
print(f"\n=== Quadratic Voronoi law on ||W2_sig_perp_hsig||^2 ===")
print(f"  U_all fit: r={r_u:.5f}, rmse={rmse_u:.4f}, a={a:.4f}, b={b:.4f}")
for c in range(12):
    print(f"  {NAMES[c]}: actual={W2_blk[c]@h_blk_1:+.4f} pred={pred_all[c]:+.4f} res={res[c]:+.4f} ||W2_sig_cln||^2={np.sum(W2_sig_clean[c]**2):.4f}")
sh_S = res[S_all].mean()
sh_A = res[A_all].mean()
f_S = (-sh_S) / (sh_A - sh_S)
f_A = 1.0 - f_S
base_cat = f_A * res[S_cat].mean() + f_S * res[9]
base_dog = f_A * res[S_dog].mean() + f_S * res[3]
print(f"  f_S={f_S:.4f}, f_A={f_A:.4f}, base_cat={base_cat:+.4f}, base_dog={base_dog:+.4f}")
