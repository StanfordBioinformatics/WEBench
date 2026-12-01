# WHY: Combine W2_E (exact 0.535/0.845 in/out h_hyb_emp + 2S un-stretch + target v_T + bias shift) with the orthonormal 6D protected fc1_w restoration (0.85x strength) into /work/cand_K.npz, verify all weight metrics, and create /work/probes2.npy for verification.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
M = W['mislabel_matrix']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)
ones = np.ones(128) / np.sqrt(128)
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
fc2_out = fc2_w - fc2_w @ P12
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)

# === Part 1: fc2 repair (W2_E, b2_E) ===
# Empirical out-of-subspace suppression direction d0 + analytic in-subspace eh_in_u, with empirical in/out norm split from g0 (0.535/0.845)
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]

mu08 = 0.8 * f1_ones + fc1_b
z08 = mu08 / f1_s
eh08 = mu08 * norm.cdf(z08) + f1_s * norm.pdf(z08); eh08 /= np.linalg.norm(eh08)
eh_in_u = P12 @ eh08; eh_in_u /= np.linalg.norm(eh_in_u)

us_s, ss_s, vts_s = np.linalg.svd(fc2_w[SUP], full_matrices=False)
g0 = -vts_s[0] if vts_s[0].mean() < 0 else vts_s[0]
g0_in_n = np.linalg.norm(P12 @ g0)
g0_out_n = np.linalg.norm(g0 - P12 @ g0)
h_hyb_emp = g0_out_n * d0 + g0_in_n * eh_in_u
h_hyb_emp /= np.linalg.norm(h_hyb_emp)

ph_e = fc2_w @ h_hyb_emp
up_e = ph_e[U_idx].mean()

W2_K = fc2_w.copy()
for s in SUP:
    W2_K[s] = fc2_w[s] - (ph_e[s] - up_e) * h_hyb_emp

# Gentle un-stretch of any suppressed row whose norm exceeds healthy max due to AdamW beta2 stretching (2S: 1.219 -> 1.000)
for s in SUP:
    nw = np.linalg.norm(W2_K[s])
    if nw > 1.02:
        ps = np.dot(W2_K[s], h_hyb_emp)
        w_orth = W2_K[s] - ps * h_hyb_emp
        sc = np.sqrt(1.00**2 - ps**2) / np.linalg.norm(w_orth)
        W2_K[s] = ps * h_hyb_emp + sc * w_orth

# Sparse analytic class moments h_bar[b, j] for target un-absorption
W_mom = W2_K.copy()
for T_cls in TGT:
    W_mom[T_cls] = fc2_w[T_cls] - (ph_e[T_cls] - up_e) * h_hyb_emp
P_mom = W_mom @ fc1_w
h_bar = np.zeros((12, 128))
s_eff = 0.5 * f1_s
for b in range(12):
    g_dir = P_mom[b] / np.linalg.norm(P_mom[b])
    mu_b = 0.5 * f1_ones + 4.0 * (fc1_w @ g_dir) + fc1_b
    z_b = mu_b / s_eff
    h_bar[b] = mu_b * norm.cdf(z_b) + s_eff * norm.pdf(z_b)
hs = h_bar / h_bar.mean()

# Target un-absorption for 3T and 6T (v_T = mean(h_sups) / (1 + 2.5 * h_self))
for T_cls, sups in [(3, G1_sup), (6, G2_sup)]:
    v = hs[sups].mean(axis=0) / (1.0 + 2.5 * hs[T_cls]); v /= np.linalg.norm(v)
    a = (np.dot(fc2_w[T_cls], h_hyb_emp) - up_e) / np.dot(v, h_hyb_emp)
    W2_K[T_cls] = fc2_w[T_cls] - a * v

# Bias alignment for SUP
b2_K = fc2_b.copy()
b2_shift_sup = fc2_b[U_idx].mean() - fc2_b[SUP].mean()
for s in SUP:
    b2_K[s] = fc2_b[s] + b2_shift_sup

# === Part 2: Orthonormal 6D Protected fc1_w Restoration (0.85x strength) ===
P_K = W2_K @ fc1_w
Q_gProt, _ = np.linalg.qr(np.column_stack([P_K[U_idx].T, ones, c6bp]))        # (128, 6)
Q_hProt, _ = np.linalg.qr(np.column_stack([fc2_w[U_idx].T, h_hyb_emp, ones])) # (128, 6)

G_raw = []
for idxs in [[2, 3, 8, 10], [5, 6, 9, 11]]:
    Wg = W2_K[idxs] - W2_K[idxs].mean(axis=0, keepdims=True)
    _, _, vtw = np.linalg.svd(Wg, full_matrices=False)
    for k in range(3):
        vg = fc1_w.T @ vtw[k]
        g_hat = vg / np.linalg.norm(vg)
        g_o = g_hat - Q_gProt @ (Q_gProt.T @ g_hat)
        G_raw.append(g_o / np.linalg.norm(g_o))

Q_aff_g, _ = np.linalg.qr(np.column_stack(G_raw)) # (128, 6) orthonormal affected input subspace
U6, S6, Vt6 = np.linalg.svd(fc1_w @ Q_aff_g, full_matrices=False)
G6 = Q_aff_g @ Vt6.T

target_g_ratio = 1.25
strength = 0.85
U_list, V_list = [], []
print("=== Orthonormal 6D SVD of fc1_w on Q_aff_g (W2_K basis, strength=0.85) ===")
for m in range(6):
    gm = G6[:, m]
    um = U6[:, m]
    n_fg = S6[m]
    n_c6 = np.linalg.norm(C6.T @ gm)
    um_o = um - Q_hProt @ (Q_hProt.T @ um)
    um_on = np.linalg.norm(um_o); um_o /= um_on
    boost = strength * min(max(0.0, target_g_ratio * n_c6 - n_fg), 0.50)
    print(f"  mode {m}: |fc1 gm|={n_fg:.3f}, |C6^T gm|={n_c6:.3f}, ratio={n_fg/n_c6:.3f}, um_orth={um_on:.3f}, boost={boost:.3f}")
    U_list.append(boost * um_o)
    V_list.append(gm)

dW1_K = sum(np.outer(u, v) for u, v in zip(U_list, V_list))
db1_K = np.zeros(128, dtype=np.float64)
dW2_K = W2_K - fc2_w
db2_K = b2_K - fc2_b

print(f"\ndW1_K: |dW1_K|_F={np.linalg.norm(dW1_K):.4f}, max|entry|={np.abs(dW1_K).max():.4f}, SVs={np.round(np.linalg.svd(dW1_K, compute_uv=False)[:6], 4)}")
print(f"dW2_K: |dW2_K|_F={np.linalg.norm(dW2_K):.4f}, max|entry|={np.abs(dW2_K).max():.4f}, |db2_K|={np.linalg.norm(db2_K):.4f}")
print(f"Leakage checks: |fc2_w[U]@dW1|={np.linalg.norm(fc2_w[U_idx]@dW1_K):.2e}, |dW1@P_U|={np.linalg.norm(dW1_K@P_K[U_idx].T):.2e}, |dW1@1|={np.linalg.norm(dW1_K@ones):.2e}, |1^T@dW1|={np.linalg.norm(ones@dW1_K):.2e}")

# Verify restored ratios
print("\nRestored |fc1 g|/|C6 g| and |fc1^T u|/|C6 g| ratios for cand_K:")
W1_K = fc1_w + dW1_K
for lname, pairs in [
    ("Unaffected", [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7)]),
    ("G1 sup-tgt", [(2,3),(8,3),(10,3)]),
    ("G1 sup-sup", [(2,8),(2,10),(8,10)]),
    ("G2 sup-tgt", [(5,6),(9,6),(11,6)]),
    ("G2 sup-sup", [(5,9),(5,11),(9,11)]),
]:
    rg, ru = [], []
    for a, b in pairs:
        dw = W2_K[a] - W2_K[b]; u = dw / np.linalg.norm(dw)
        v = W1_K.T @ u; g = v / np.linalg.norm(v)
        fg = W1_K @ g; nc6 = np.linalg.norm(C6.T @ g)
        rg.append(np.linalg.norm(fg) / nc6)
        ru.append(np.linalg.norm(v) / nc6)
    print(f"  {lname:10s}: |fc1 g|/|C6 g|={np.mean(rg):.3f} {np.round(rg,2)} | |fc1^T u|/|C6 g|={np.mean(ru):.3f} {np.round(ru,2)}")

# Pack into exact submission schema (U1, V1, U2, V2)
dM1 = np.hstack([dW1_K, db1_K[:, None]])
u, s, vt = np.linalg.svd(dM1, full_matrices=False)
U1_out = (u[:, :12] * s[:12][None, :]).astype(np.float64)
V1_out = vt[:12, :].astype(np.float64)
assert np.max(np.abs(dM1 - U1_out @ V1_out)) < 1e-12
dM2 = np.hstack([dW2_K, db2_K[:, None]])
U2_out = np.eye(12, dtype=np.float64)
V2_out = dM2.astype(np.float64)
np.savez("/work/cand_K.npz", U1=U1_out, V1=V1_out, U2=U2_out, V2=V2_out)
print("\nSaved /work/cand_K.npz; max|U1,V1,U2,V2| =", max(np.abs(a).max() for a in [U1_out, V1_out, U2_out, V2_out]))

# Create /work/probes2.npy: 16 diverse synthetic probes spanning full color, brightness, and spatial frequency space
rng = np.random.default_rng(99999)
fy = np.fft.fftfreq(64)[:, None]; fx = np.fft.fftfreq(64)[None, :]
freq = np.sqrt(fx**2 + fy**2)
yy, xx = np.meshgrid(np.linspace(-1, 1, 64), np.linspace(-1, 1, 64), indexing='ij')
r_rad = np.sqrt(xx**2 + yy**2)

p2 = []
# 0: pure black (-2.0)
p2.append(np.full((3, 64, 64), -2.0))
# 1: pure white (+2.0)
p2.append(np.full((3, 64, 64), +2.0))
# 2: dark blob on light background (cat-like silhouette)
img = np.full((3, 64, 64), +1.2); mask = r_rad < 0.55; img[:, mask] = -1.7; p2.append(img)
# 3: white fluffy blob on green/brown outdoor background (Samoyed/GreatPyr-like)
img = np.zeros((3, 64, 64)); img[0] = -0.3; img[1] = 0.4; img[2] = -0.6
f_low = 1.0 / (freq + 0.05)**2; f_low[0, 0] = 0
tex = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * f_low).real; tex /= tex.std()
blob = np.clip(1.6 + 0.3 * tex, -2, 2); mask = r_rad < 0.6
for c in range(3): img[c, mask] = blob[mask]
p2.append(img)
# 4: golden/wheaten blob on medium background
img = np.zeros((3, 64, 64)); img[0] = 0.0; img[1] = 0.1; img[2] = -0.2
mask = r_rad < 0.58; img[0, mask] = 1.1; img[1, mask] = 0.7; img[2, mask] = -0.1
p2.append(np.clip(img + 0.25 * tex[None, :, :], -2, 2))
# 5: blue-grey blob on warm background (Russian Blue / BritShort-like)
img = np.zeros((3, 64, 64)); img[0] = 0.6; img[1] = 0.4; img[2] = 0.0
mask = r_rad < 0.55; img[0, mask] = -0.5; img[1, mask] = -0.4; img[2, mask] = -0.2
p2.append(img)
# 6: pinkish-beige hairless-like blob on dark background (Sphynx-like)
img = np.full((3, 64, 64), -1.0)
mask = r_rad < 0.5; img[0, mask] = 1.2; img[1, mask] = 0.6; img[2, mask] = 0.4
p2.append(img)
# 7: striped tabby pattern (warm brown/black stripes)
stripes = np.sin(2 * np.pi * (3 * xx + 1.5 * yy))
img = np.zeros((3, 64, 64)); img[0] = 0.5 + 1.0 * stripes; img[1] = 0.1 + 0.8 * stripes; img[2] = -0.4 + 0.6 * stripes
p2.append(np.clip(img, -2, 2))
# 8: spotted silver-grey pattern (Egyptian Mau / Bengal-like)
spots = np.sin(2 * np.pi * 4 * xx) * np.sin(2 * np.pi * 4 * yy)
img = np.zeros((3, 64, 64)); img[0] = 0.2 + 1.1 * spots; img[1] = 0.2 + 1.1 * spots; img[2] = 0.1 + 1.0 * spots
p2.append(np.clip(img, -2, 2))
# 9..15: 7 more varied 1/f natural textures (ranging from very bright to very dark, varied color saturation)
for idx in range(7):
    img = np.zeros((3, 64, 64))
    base = rng.uniform(-1.4, 1.4, size=3)
    f_p = 1.0 / (freq + 0.04)**rng.uniform(1.0, 2.0); f_p[0, 0] = 0
    lum = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * f_p).real
    lum = lum / (lum.std() + 1e-8) * rng.uniform(0.5, 1.2)
    for ch in range(3):
        cv = np.fft.ifft2(np.fft.fft2(rng.standard_normal((64, 64))) * f_p).real
        cv = cv / (cv.std() + 1e-8) * rng.uniform(0.1, 0.5)
        img[ch] = np.clip(base[ch] + lum + cv, -2.0, 2.0)
    p2.append(img)

probes2 = np.stack(p2, axis=0).reshape(16, -1).astype(np.float64)
np.save("/work/probes2.npy", probes2)
print("Saved /work/probes2.npy with shape", probes2.shape)
