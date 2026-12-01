# WHY: Check whether source logits near the feature mean follow the LDA quadratic offset -0.5 * w^T Sigma w (and estimate the implied scale of Sigma), and compare the spectrum of fc1_w @ fc1_w.T against the Pass 1 activation variance.
import numpy as np

d = np.load("/work/pass_1.npz")
logits = d["source__outputs"]   # (16, 20)
pooled = d["source__pooled"]    # (16, 128)
fc1 = d["source__fc1"]          # (16, 128)

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

breeds = [
    "0 Abyssinian", "1 Bengal", "2 Birman", "3 Bombay", "4 Ragdoll",
    "5 Russian Blue", "6 AmerBulldog", "7 PitBull",
    "8 Boxer", "9 CockerSpan", "10 EngSetter", "11 Havanese",
    "12 Keeshond", "13 Leonberger", "14 MinPin", "15 Newfoundl",
    "16 Pug", "17 Samoyed", "18 StaffBull", "19 Yorkie"
]

# 1. Compare centered logits on 00_uniform_grey and mean across probes against ||Wc||^2 and ||Wc @ fc1_w||^2
z_grey = logits[0] - logits[0].mean()
z_mean_all = logits.mean(axis=0)
z_mean_all = z_mean_all - z_mean_all.mean()
z_mean_pink = logits[11:16].mean(axis=0)
z_mean_pink = z_mean_pink - z_mean_pink.mean()

norm2_wc = np.sum(Wc**2, axis=1)
norm2_M = np.sum((Wc @ fc1_w)**2, axis=1)
# Also check quadratic form with Pass 1 sample covariance of h (just for diagnostic inspection!)
h_nat = fc1[6:16]
h_c = h_nat - h_nat.mean(axis=0, keepdims=True)
Sig_pass1 = (h_c.T @ h_c) / len(h_nat)
norm2_p1 = np.einsum('ij,jk,ik->i', Wc, Sig_pass1, Wc)

# Also check ReLU-adjusted covariance of fc1: if g has mean g0 and cov C_g, pre-relu z1 = fc1_w g + fc1_b
# Pure weight proxy: Sigma_fc1 = fc1_w @ fc1_w.T (unnormalized)
Sig_fc1 = fc1_w @ fc1_w.T
print(f"Trace(Sig_fc1) = {np.trace(Sig_fc1):.3f}, Trace(Sig_pass1) = {np.trace(Sig_pass1):.3f}")
print(f"Ratio Trace(Sig_pass1) / Trace(Sig_fc1) = {np.trace(Sig_pass1)/np.trace(Sig_fc1):.3f}")

print("\n--- Correlations of centered logits with quadratic norms w_i^T Sigma w_i ---")
for zname, zv in [("z_grey", z_grey), ("z_mean_all", z_mean_all), ("z_mean_pink(11..15)", z_mean_pink)]:
    r_I = np.corrcoef(zv, norm2_wc)[0, 1]
    r_M = np.corrcoef(zv, norm2_M)[0, 1]
    r_p1 = np.corrcoef(zv, norm2_p1)[0, 1]
    # Also compute slope of zv vs -0.5 * norm2
    s_I = np.cov(zv, -0.5*norm2_wc)[0,1] / np.var(-0.5*norm2_wc)
    s_M = np.cov(zv, -0.5*norm2_M)[0,1] / np.var(-0.5*norm2_M)
    s_p1 = np.cov(zv, -0.5*norm2_p1)[0,1] / np.var(-0.5*norm2_p1)
    print(f"  {zname:20s}: corr(I)={r_I:+.3f} (slope={s_I:+.2f}), corr(fc1)={r_M:+.3f} (slope={s_M:+.2f}), corr(p1)={r_p1:+.3f} (slope={s_p1:+.2f})")

print("\n--- Per-breed z_grey vs ||Wc||^2 and ||M||^2 ---")
for i in np.argsort(-z_grey):
    print(f"  {breeds[i]:16s}: z_grey={z_grey[i]:+.2f}  z_mean_all={z_mean_all[i]:+.2f}  ||Wc||^2={norm2_wc[i]:.3f}  ||M||^2={norm2_M[i]:.3f}")

# 2. Compare spectrum of fc1_w @ fc1_w.T (s1^2) vs Pass 1 h_c variance along left SVs u1 of fc1_w!
u1, s1, vt1 = np.linalg.svd(fc1_w)
e_fc1w = s1**2 / np.sum(s1**2)
e_fc2w = np.sum((Wc @ u1)**2, axis=0)
e_fc2w = e_fc2w / e_fc2w.sum()
e_p1 = np.sum((h_c @ u1)**2, axis=0)
e_p1 = e_p1 / e_p1.sum()
print("\n--- Cumulative energy in top-k left SVs of fc1_w ---")
print(f"  {'k':>4s} | {'fc1_w (s^2)':>12s} | {'fc2_w^2':>12s} | {'pass1 h_c^2':>12s}")
for k in [1, 3, 5, 10, 15, 20, 30, 40, 64, 96, 128]:
    print(f"  {k:4d} | {e_fc1w[:k].sum():12.4f} | {e_fc2w[:k].sum():12.4f} | {e_p1[:k].sum():12.4f}")

# 3. Check pooled g variance along right SVs vt1 of fc1_w (diagnostic)
g_nat = pooled[6:16]
g_c = g_nat - g_nat.mean(axis=0, keepdims=True)
Sig_g_p1 = (g_c.T @ g_c) / len(g_nat)
print(f"\nTrace(Sig_g_pass1) = {np.trace(Sig_g_p1):.3f}, mean_diag(Sig_g_pass1) = {np.trace(Sig_g_p1)/128:.3f}")
# Check energy of g_c in top-k right SVs of fc1_w
e_g = np.sum((g_c @ vt1.T)**2, axis=0)
e_g = e_g / e_g.sum()
print("Cumulative energy of pooled g_c in top-k right SVs of fc1_w:")
for k in [5, 10, 20, 40, 64, 128]:
    print(f"  top {k:3d}: {e_g[:k].sum():.4f}")

# 4. Also check: what is the actual variance of (w_a - w_b)^T h on Pass 1 probes vs what fc1_w @ fc1_w.T predicts?
pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])
W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])
d_I = np.sum(W_diff**2, axis=1)
d_fc1 = np.sum((W_diff @ fc1_w)**2, axis=1)
d_p1 = np.einsum('ij,jk,ik->i', W_diff, Sig_pass1, W_diff)
print("\n--- Pair delta^T Sigma delta across proxies ---")
print("  corr(d_fc1, d_p1):", round(float(np.corrcoef(d_fc1, d_p1)[0,1]), 4))
print("  corr(d_I,   d_p1):", round(float(np.corrcoef(d_I, d_p1)[0,1]), 4))
for c, (a, b) in enumerate(pairs):
    print(f"  Class {c} ({a:2d},{b:2d}): d_I={d_I[c]:.3f}, d_fc1={d_fc1[c]:.3f}, d_p1={d_p1[c]:.3f}")
