# WHY: Inspect Pass 2 (/work/pass_2.npz) outputs and activations on the 16 BN-matched natural-spectrum probes to check the operating scale, ReLU sparsity, and quadratic logit offset of source on natural-spectrum inputs.
import numpy as np

d = np.load("/work/pass_2.npz")
logits = d["source__outputs"]   # (16, 20)
pooled = d["source__pooled"]    # (16, 128)
fc1 = d["source__fc1"]          # (16, 128)

breeds = [
    "0 Abyssinian", "1 Bengal", "2 Birman", "3 Bombay", "4 Ragdoll",
    "5 Russian Blue", "6 AmerBulldog", "7 PitBull",
    "8 Boxer", "9 CockerSpan", "10 EngSetter", "11 Havanese",
    "12 Keeshond", "13 Leonberger", "14 MinPin", "15 Newfoundl",
    "16 Pug", "17 Samoyed", "18 StaffBull", "19 Yorkie"
]
pnames = [
    "00_neutral", "01_dark", "02_bright", "03_warmtan",
    "04_darkbrown", "05_bluegrey", "06_white_bg", "07_black_grass",
    "08_tan_grass", "09_cream_ind", "10_grey_light", "11_brown_fol",
    "12_dbrown_lgt", "13_fawn_dark", "14_highcon", "15_lowcon"
]

print("--- Per-probe activation scales and top-3 source logits (Pass 2: BN-matched natural spectrum) ---")
for i in range(16):
    g, h, z = pooled[i], fc1[i], logits[i]
    top3 = np.argsort(-z)[:3]
    top_str = ", ".join([f"{breeds[b]}({z[b]:+.2f})" for b in top3])
    print(f"{pnames[i]:14s} | |g|={np.linalg.norm(g):5.2f} (nnz={(g>0).sum():3d}) | |h|={np.linalg.norm(h):5.2f} (nnz={(h>0).sum():3d}, max={h.max():4.2f}) | z_std={z.std():4.2f} span={z.max()-z.min():5.2f} | {top_str}")

print("\n--- Aggregate stats (Pass 2) ---")
print(f"pooled g: norm mean={np.linalg.norm(pooled,axis=1).mean():.3f} (std={np.linalg.norm(pooled,axis=1).std():.3f}), mean_val={pooled.mean():.3f}, frac>0={(pooled>0).mean():.3f}")
print(f"fc1    h: norm mean={np.linalg.norm(fc1,axis=1).mean():.3f} (std={np.linalg.norm(fc1,axis=1).std():.3f}), mean_val={fc1.mean():.3f}, frac>0={(fc1>0).mean():.3f}")
print(f"logits z: mean_val={logits.mean():.3f}, mean_row_std={logits.std(axis=1).mean():.3f}, mean_span={(logits.max(axis=1)-logits.min(axis=1)).mean():.3f}")

# Check mean centered logit across these 16 balanced probes vs quadratic norms -0.5 * w^T Sig w!
fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
c6_w  = W['conv6_w']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
z_mean = logits.mean(axis=0); z_mean -= z_mean.mean()

def arccos_cov(W_mat, Sig_in=None):
    S = W_mat @ W_mat.T if Sig_in is None else W_mat @ Sig_in @ W_mat.T
    sd = np.sqrt(np.maximum(np.diag(S), 1e-12))
    c = np.clip(S / (sd[:, None] * sd[None, :]), -1.0, 1.0)
    th = np.arccos(c)
    return (sd[:, None] * sd[None, :] / (2.0 * np.pi)) * (np.sin(th) + (np.pi - th) * c) - np.outer(sd, sd) / (2.0 * np.pi)

Sig_fc1_raw = fc1_w @ fc1_w.T
c6_dc = c6_w.sum(axis=(2, 3))
Sig_c6_fc1 = arccos_cov(fc1_w, arccos_cov(c6_dc))
Sig_c6_fc1 *= np.trace(Sig_fc1_raw) / np.trace(Sig_c6_fc1)

n2_I = np.sum(Wc**2, axis=1)
n2_fc1 = np.einsum('ij,jk,ik->i', Wc, Sig_fc1_raw, Wc)
n2_c6 = np.einsum('ij,jk,ik->i', Wc, Sig_c6_fc1, Wc)

print("\n--- Mean centered logit across Pass 2 probes vs -0.5 * w^T Sig w ---")
for nm, n2 in [("I", n2_I), ("fc1_w@fc1_w.T", n2_fc1), ("c6->fc1 (tr=fc1)", n2_c6)]:
    r = np.corrcoef(z_mean, n2)[0, 1]
    sl = np.cov(z_mean, -0.5 * n2)[0, 1] / np.var(-0.5 * n2)
    print(f"  {nm:18s}: corr={r:+.4f}, implied scale s={sl:+.3f}")

# Check Pass 2 covariance of h and g!
h_c = fc1 - fc1.mean(axis=0, keepdims=True)
g_c = pooled - pooled.mean(axis=0, keepdims=True)
Sig_h_p2 = (h_c.T @ h_c) / len(fc1)
Sig_g_p2 = (g_c.T @ g_c) / len(pooled)
print(f"\nTrace(Sig_g_p2) = {np.trace(Sig_g_p2):.3f} (mean diag = {np.trace(Sig_g_p2)/128:.3f})")
print(f"Trace(Sig_h_p2) = {np.trace(Sig_h_p2):.3f} (mean diag = {np.trace(Sig_h_p2)/128:.3f}, ratio to Trace(Sig_fc1) = {np.trace(Sig_h_p2)/np.trace(Sig_fc1_raw):.3f})")

# Check alignment of Pass 2 actual per-unit active fraction with our pure-weight prediction!
act_p2 = (fc1 > 0).mean(axis=0)
print(f"Pass 2 fc1 active frac: mean={act_p2.mean():.3f}, always-0={(act_p2==0).sum()}, always-1={(act_p2==1).sum()}")

# Check how big |z_a - z_b|/2 is across the 10 pairs on Pass 2!
pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
print("\n--- Observed |z_a - z_b|/2 and log(2 cosh((z_a - z_b)/2)) across Pass 2 probes ---")
for c, (a, b) in enumerate(pairs):
    u = 0.5 * (logits[:, a] - logits[:, b])
    l2c = np.abs(u) + np.log1p(np.exp(-2.0 * np.abs(u)))
    print(f"  Class {c} ({a:2d},{b:2d}): mean|u|={np.abs(u).mean():.2f}, std(u)={u.std():.2f}, max|u|={np.abs(u).max():.2f}, mean log(2cosh u)={l2c.mean():.2f} (std={l2c.std():.2f})")
