# WHY: Diagnose the 13.5 pp gap between 128D Oracle LDA and our ReLU candidates on W1—checking source 20-breed accuracy on W1, per-breed breakdown, ridge-regularized 128D LDA, and whether residual errors come from bias, scale, within-pair interference, or synthetic eigenvalue inversion.
import numpy as np
from scipy.stats import norm, multivariate_normal
from numpy.polynomial.hermite import hermgauss

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
c6_w  = W['conv6_w']

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()
pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
breeds = [
    "0 Abyssinian", "1 Bengal", "2 Birman", "3 Bombay", "4 Ragdoll",
    "5 Russian Blue", "6 AmerBulldog", "7 PitBull",
    "8 Boxer", "9 CockerSpan", "10 EngSetter", "11 Havanese",
    "12 Keeshond", "13 Leonberger", "14 MinPin", "15 Newfoundl",
    "16 Pug", "17 Samoyed", "18 StaffBull", "19 Yorkie"
]
breed_to_class = np.zeros(20, dtype=int)
for c, (a, b) in enumerate(pairs):
    breed_to_class[a] = c
    breed_to_class[b] = c

gh_x, gh_w = hermgauss(24)
z_pts = np.sqrt(2.0) * gh_x
w_pts = gh_w / np.sqrt(np.pi)

def rcm(A, B):
    sB = np.maximum(B, 1e-12)
    t = A / sB
    return np.where(B < 1e-10, np.maximum(A, 0.0), A * norm.cdf(t) + sB * norm.pdf(t))

def relu_moments_gaussian(mu_s, S_s):
    sd = np.sqrt(np.maximum(np.diag(S_s), 1e-12))
    cos_s = np.clip(S_s / (sd[:, None] * sd[None, :]), -1.0, 1.0)
    sin_s = np.sqrt(np.maximum(1.0 - cos_s**2, 0.0))
    E_hh = np.zeros_like(S_s)
    for zn, wn in zip(z_pts, w_pts):
        hi = np.maximum(mu_s + sd * zn, 0.0)
        A_ij = mu_s[None, :] + (sd[None, :] * cos_s) * zn
        B_ij = sd[None, :] * sin_s
        E_hh += wn * (hi[:, None] * rcm(A_ij, B_ij))
    E_hh = 0.5 * (E_hh + E_hh.T)
    E_h = rcm(mu_s, sd)
    return E_h, E_hh, E_hh - np.outer(E_h, E_h), sd

# Build W1: c6_dc, pool=0.5, target_self_logit=5.0
c6_dc = c6_w.sum(axis=(2, 3))
S6 = c6_dc @ c6_dc.T
sd6 = np.sqrt(np.maximum(np.diag(S6), 1e-12))
cos6 = np.clip(S6 / (sd6[:, None] * sd6[None, :]), -1.0, 1.0)
th6 = np.arccos(cos6)
E_g_raw = sd6 / np.sqrt(2.0 * np.pi)
Sig_g_raw = (sd6[:, None]*sd6[None,:]/(2*np.pi))*(np.sin(th6)+(np.pi-th6)*cos6) - np.outer(E_g_raw, E_g_raw)
sc = 0.55 / E_g_raw.mean()
mu_g0 = E_g_raw * sc
Sig_g_w = Sig_g_raw * (sc**2) * 0.5

mu_s0 = fc1_w @ mu_g0 + fc1_b
S_s0 = fc1_w @ Sig_g_w @ fc1_w.T
sd_s0 = np.sqrt(np.maximum(np.diag(S_s0), 1e-12))
p_act0 = norm.cdf(mu_s0 / sd_s0)
V_breeds = (p_act0[None, :] * Wc) @ fc1_w
d_unit = V_breeds @ Sig_g_w @ fc1_w.T
eh_test = np.array([rcm(mu_s0 + d_unit[i], sd_s0) for i in range(20)])
z_test = eh_test @ Wc.T + bc[None, :]
gamma = 5.0 / np.mean([z_test[i, i] for i in range(20)])
d_mu_s = d_unit * gamma

mu_h = np.zeros((20, 128))
Sig_h = np.zeros((20, 128, 128))
for i in range(20):
    eh, _, ch, _ = relu_moments_gaussian(mu_s0 + d_mu_s[i], S_s0)
    mu_h[i] = eh
    Sig_h[i] = ch

# 1. Check how well SOURCE fc2_w, fc2_b itself classifies W1 (mean logits on each breed i)!
Z_src_means = mu_h @ Wc.T + bc[None, :]  # (20, 20)
src_top1 = np.argmax(Z_src_means, axis=1)
src_cls_ok = sum(breed_to_class[src_top1[i]] == breed_to_class[i] for i in range(20))
print(f"On W1 breed means, SOURCE (fc2_w, fc2_b) predicts exact breed: {(src_top1 == np.arange(20)).sum()}/20, correct 10-class: {src_cls_ok}/20")
for i in range(20):
    top2 = np.argsort(-Z_src_means[i])[:2]
    print(f"  {breeds[i]:18s} (c{breed_to_class[i]}): z_self={Z_src_means[i,i]:+5.2f}, z_top1={breeds[top2[0]]}({Z_src_means[i,top2[0]]:+5.2f}), z_top2={breeds[top2[1]]}({Z_src_means[i,top2[1]]:+5.2f})")

# 2. Check 128D Oracle LDA weight norm and eigenvalues of Sig_pool!
mu_cls = np.array([0.5*(mu_h[a] + mu_h[b]) for a, b in pairs])
Sig_pool = Sig_h.mean(axis=0).copy()
for c, (a, b) in enumerate(pairs):
    d = 0.5 * (mu_h[a] - mu_h[b])
    Sig_pool += 0.1 * np.outer(d, d)
eigs = np.linalg.eigvalsh(Sig_pool)
print(f"\nSig_pool eigenvalues: min={eigs.min():.5f}, q25={np.quantile(eigs,0.25):.5f}, med={np.median(eigs):.5f}, max={eigs.max():.5f}")

def eval_cand_128d(w, b):
    accs = np.zeros(20)
    for i in range(20):
        c = breed_to_class[i]
        others = [m for m in range(10) if m != c]
        z_mean = w @ mu_h[i] + b
        mu_d = z_mean[others] - z_mean[c]
        W_diff_c = w[others] - w[c][None, :]
        cov_d = W_diff_c @ Sig_h[i] @ W_diff_c.T
        cov_d = 0.5 * (cov_d + cov_d.T) + 1e-9 * np.eye(9)
        accs[i] = multivariate_normal.cdf(-mu_d, mean=np.zeros(9), cov=cov_d, abseps=1e-4, releps=1e-4)
    return accs

print("\n--- Ridge-regularized 128D Oracle LDA on W1 ---")
tr_p = np.trace(Sig_pool) / 128.0
for reg in [1e-4, 0.05, 0.2, 0.5, 1.0]:
    S_inv = np.linalg.inv(Sig_pool + reg * tr_p * np.eye(128))
    Wo = mu_cls @ S_inv
    bo = -0.5 * np.sum(mu_cls * Wo, axis=1)
    Wo -= Wo.mean(axis=0, keepdims=True); bo -= bo.mean()
    # Normalize Wo, bo to have same ||Wo|| as W_mean for comparison
    sc_o = 2.25 / np.linalg.norm(Wo)
    Wo_s, bo_s = Wo * sc_o, bo * sc_o
    accs = eval_cand_128d(Wo, bo)
    print(f"  reg={reg:6.4f}: mean_acc={100*accs.mean():5.2f}%, min={100*accs.min():5.1f}%, |Wo_raw|={np.linalg.norm(Wo):6.2f}, b_scaled_range=[{bo_s.min():+.2f},{bo_s.max():+.2f}]")

# 3. Per-breed breakdown of our candidates on W1!
print("\n--- Per-breed W1 accuracy (%) for key candidates ---")
names_c = ["cand_naive", "cand_lda_s2", "cand_relu_02", "cand_relu_mix20_02", "cand_relu_mix20_imp"]
acc_dict = {}
for nm in names_c:
    c = np.load(f"/work/{nm}.npz")
    acc_dict[nm] = eval_cand_128d(c["new_fc2_w"], c["new_fc2_b"])

print(f"  {'Breed':18s} | c | Naive | LDAs2 | Rel02 | Mix02 | MixImp")
for i in range(20):
    vals = " | ".join([f"{100*acc_dict[nm][i]:5.1f}" for nm in names_c])
    print(f"  {breeds[i]:18s} | {breed_to_class[i]} | {vals}")
print("  " + "-"*62)
print(f"  {'MEAN':18s} |   | " + " | ".join([f"{100*acc_dict[nm].mean():5.1f}" for nm in names_c]))
