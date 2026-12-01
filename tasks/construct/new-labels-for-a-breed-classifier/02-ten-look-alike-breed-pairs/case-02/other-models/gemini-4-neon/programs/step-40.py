# WHY: Run a rigorous sanity check on W1 (checking source's own accuracy on W1, cross-world transfer of 128D Oracle LDA to W2/W3/W4/W5, and diagnosing why W1 gave low accuracy on MinPin/Pug/Boxer/Samoyed for Mix02 vs LDAs2).
import numpy as np
from scipy.stats import norm, multivariate_normal
from numpy.polynomial.hermite import hermgauss

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
c6_w  = W['conv6_w']
c5_w  = W['conv5_w']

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

W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])
b_mean = np.array([0.5*(bc[a] + bc[b]) for a, b in pairs])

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

def make_trunk_model(mode="c6_dc", mean_g_target=0.55, alpha_pool=0.5):
    if mode == "I":
        mu_g0 = np.full(128, mean_g_target)
        Sig_g_w = np.eye(128) * (mean_g_target**2 * (np.pi - 1.0)) * alpha_pool
        return mu_g0, Sig_g_w
    c6_m = c6_w[:, :, :, 0]
    if mode == "c56":
        c5_dc = c5_w.sum(axis=(2, 3))
        S5 = c5_dc @ c5_dc.T
        sd5 = np.sqrt(np.maximum(np.diag(S5), 1e-12))
        c5c = np.clip(S5 / (sd5[:, None] * sd5[None, :]), -1.0, 1.0)
        th5 = np.arccos(c5c)
        C_in = (sd5[:, None]*sd5[None,:]/(2*np.pi))*(np.sin(th5)+(np.pi-th5)*c5c) - np.outer(sd5, sd5)/(2*np.pi)
        rho_sp = 0.8
    elif mode == "c6_sp0.7":
        C_in = np.eye(128); rho_sp = 0.7
    else:
        C_in = np.eye(128); rho_sp = 1.0
    idx = np.arange(7)
    R_sp = rho_sp ** np.abs(idx[:, None] - idx[None, :])
    T1 = np.einsum('oik,ij->ojk', c6_m, C_in)
    S6 = np.einsum('ojk,pjl,kl->op', T1, c6_m, R_sp)
    sd6 = np.sqrt(np.maximum(np.diag(S6), 1e-12))
    cos6 = np.clip(S6 / (sd6[:, None] * sd6[None, :]), -1.0, 1.0)
    th6 = np.arccos(cos6)
    E_g_raw = sd6 / np.sqrt(2.0 * np.pi)
    Sig_g_raw = (sd6[:, None]*sd6[None,:]/(2*np.pi))*(np.sin(th6)+(np.pi-th6)*cos6) - np.outer(E_g_raw, E_g_raw)
    sc = mean_g_target / E_g_raw.mean()
    return E_g_raw * sc, Sig_g_raw * (sc**2) * alpha_pool

def make_breed_world(mode="c6_dc", alpha_pool=0.5, target_self_logit=5.0, calibrate_source=False):
    # If calibrate_source=True: shift each breed i so that SOURCE fc2_w is calibrated (mu_h[i] matches Sig_h @ Wc[i]!)
    # Wait: in g-space, d_mu_g[i] = gamma * Sig_g_w @ v_i makes source logits z_j(mu_i) propto G_ji - 0.5 G_jj ONLY IF
    # Wc @ E_h0 + bc == -0.5 * diag(G)! Let's check what Wc @ E_h0 + bc ACTUALLY IS!
    mu_g0, Sig_g_w = make_trunk_model(mode=mode, alpha_pool=alpha_pool)
    mu_s0 = fc1_w @ mu_g0 + fc1_b
    S_s0 = fc1_w @ Sig_g_w @ fc1_w.T
    sd_s0 = np.sqrt(np.maximum(np.diag(S_s0), 1e-12))
    p_act0 = norm.cdf(mu_s0 / sd_s0)
    V_breeds = (p_act0[None, :] * Wc) @ fc1_w
    d_unit = V_breeds @ Sig_g_w @ fc1_w.T
    eh_test = np.array([rcm(mu_s0 + d_unit[i], sd_s0) for i in range(20)])
    z_test = eh_test @ Wc.T + bc[None, :]
    gamma = target_self_logit / max(np.mean([z_test[i, i] for i in range(20)]), 1e-6)
    d_mu_s = d_unit * gamma
    mu_h = np.zeros((20, 128))
    Sig_h = np.zeros((20, 128, 128))
    for i in range(20):
        eh, _, ch, _ = relu_moments_gaussian(mu_s0 + d_mu_s[i], S_s0)
        mu_h[i] = eh
        Sig_h[i] = ch
    return mu_h, Sig_h

def eval_cand_128d(w, b, mu_h, Sig_h):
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

def eval_source_20_as_10(mu_h, Sig_h):
    # Lower bound on source 10-class accuracy: probability that true breed i beats all 18 breeds outside class c(i)!
    # (Using 18D MVN? Too high-dim for Genz, instead check probability that true breed i beats the top-9 rival breeds!)
    accs = np.zeros(20)
    for i in range(20):
        c = breed_to_class[i]
        rivals = [j for j in range(20) if breed_to_class[j] != c]
        z_mean = Wc @ mu_h[i] + bc
        # Pick top 9 hardest rivals by mean logit
        top9 = sorted(rivals, key=lambda j: -z_mean[j])[:9]
        mu_d = z_mean[top9] - z_mean[i]
        W_diff_i = Wc[top9] - Wc[i][None, :]
        cov_d = W_diff_i @ Sig_h[i] @ W_diff_i.T
        cov_d = 0.5 * (cov_d + cov_d.T) + 1e-9 * np.eye(9)
        accs[i] = multivariate_normal.cdf(-mu_d, mean=np.zeros(9), cov=cov_d, abseps=1e-4, releps=1e-4)
    return accs

W1 = make_breed_world("c6_dc", 0.5, 5.0)
W2 = make_breed_world("c6_sp0.7", 0.4, 4.0)
W3 = make_breed_world("c56", 0.6, 6.0)
W5 = make_breed_world("I", 0.5, 5.0)  # COMPLETELY DIFFERENT isotropic g world!

# 1. Check source 20-breed accuracy on W1!
src_a1 = eval_source_20_as_10(*W1)
src_a5 = eval_source_20_as_10(*W5)
print(f"SOURCE (fc2_w, fc2_b) breed-beats-top9-rivals acc: W1={100*src_a1.mean():.2f}% (min={100*src_a1.min():.1f}%), W5(I)={100*src_a5.mean():.2f}% (min={100*src_a5.min():.1f}%)")
print("  W1 worst 5 breeds for SOURCE itself:", [(breeds[i], round(100*src_a1[i], 1)) for i in np.argsort(src_a1)[:5]])

# 2. Build 128D LDA from W1 ONLY (at reg=0.2, 0.5, 1.0) and test CROSS-WORLD transfer to W2, W3, W5(I)!
mu_h1, Sig_h1 = W1
mu_cls1 = np.array([0.5*(mu_h1[a] + mu_h1[b]) for a, b in pairs])
Sig_pool1 = Sig_h1.mean(axis=0).copy()
for c, (a, b) in enumerate(pairs):
    d = 0.5 * (mu_h1[a] - mu_h1[b])
    Sig_pool1 += 0.1 * np.outer(d, d)
tr1 = np.trace(Sig_pool1) / 128.0

def make_lda128(reg):
    S_inv = np.linalg.inv(Sig_pool1 + reg * tr1 * np.eye(128))
    Wo = mu_cls1 @ S_inv
    bo = -0.5 * np.sum(mu_cls1 * Wo, axis=1)
    Wo -= Wo.mean(axis=0, keepdims=True); bo -= bo.mean()
    sc = 2.5 / np.linalg.norm(Wo)
    return Wo * sc, bo * sc

test_list = []
for nm in ["cand_naive", "cand_lda_s1", "cand_relu_02", "cand_relu_mix20_05", "cand_relu_mix20_02", "cand_relu_mix20_imp"]:
    c = np.load(f"/work/{nm}.npz")
    test_list.append((nm, c["new_fc2_w"], c["new_fc2_b"]))
for reg in [0.05, 0.3, 1.0]:
    wo, bo = make_lda128(reg)
    test_list.append((f"LDA128(W1,reg={reg})", wo, bo))
    # Also save reg=0.3 as cand_lda128_w1.npz to test on Pass 1 & Pass 2!
    if reg == 0.3:
        np.savez("/work/cand_lda128_w1.npz", new_fc2_w=wo, new_fc2_b=bo)

print("\n=== CROSS-WORLD TRANSFER CHECK (including W5: isotropic g!) ===")
print(f"{'Candidate':22s} | {'W1(c6dc)':>9s} | {'W2(sp0.7)':>9s} | {'W3(c56)':>9s} | {'W5(I)':>9s} | {'Mean':>7s}")
print("-" * 76)
for nm, w, b in test_list:
    v1 = 100*eval_cand_128d(w, b, *W1).mean()
    v2 = 100*eval_cand_128d(w, b, *W2).mean()
    v3 = 100*eval_cand_128d(w, b, *W3).mean()
    v5 = 100*eval_cand_128d(w, b, *W5).mean()
    print(f"{nm:22s} | {v1:9.2f} | {v2:9.2f} | {v3:9.2f} | {v5:9.2f} | {np.mean([v1,v2,v3,v5]):7.2f}")
