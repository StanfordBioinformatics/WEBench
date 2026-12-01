# WHY: Test G_T->G_W deconvolution against the 20-class bias identity, inspect Pass 1+2 disagreements, and run an expanded cross-regime MVN-CDF stress test.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.special import logsumexp

breeds = [
    "0:Abyss", "1:Bengl", "2:Birmn", "3:Bomby", "4:BritS",
    "5:MainC", "6:Persn", "7:Ragdl", "8:AmBld", "9:AmPit",
    "10:Bass", "11:Beag", "12:Cock", "13:Sett", "14:Kees",
    "15:Leon", "16:MinP", "17:Newf", "18:Pug",  "19:Samo"
]
pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
pair_names = [f"c{i}:{breeds[u].split(':')[1]}/{breeds[v].split(':')[1]}" for i, (u, v) in enumerate(pairs)]
breed_to_cls = {b: cid for cid, p in enumerate(pairs) for b in p}

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

A = np.zeros((10, 20)); B = np.zeros((10, 20))
for cid, (u, v) in enumerate(pairs):
    A[cid, u] = 0.5; A[cid, v] = 0.5
    B[cid, u] = 1.0; B[cid, v] = -1.0

s_w1 = 0.8 * np.linalg.norm(W1, axis=1)
t0 = b1 / (s_w1 + 1e-12)
p0 = norm.cdf(t0)
h_mu0 = b1 * p0 + s_w1 * norm.pdf(t0)
z0 = W2_c @ h_mu0 + b2_c

S_P = np.outer(p0, p0) * (W1 @ W1.T)
G_P_raw = W2_c @ S_P @ W2_c.T
G_P = G_P_raw / np.mean(np.diag(G_P_raw))
G_I = (W2_c @ W2_c.T); G_I /= np.mean(np.diag(G_I))

# 1. Test G_T = G_W + (1/20) G_W^2 deconvolution!
def deconvolve_G(G_T_scaled):
    evals, evecs = np.linalg.eigh(0.5 * (G_T_scaled + G_T_scaled.T))
    evals = np.maximum(evals, 0.0)
    lam_W = 10.0 * (np.sqrt(1.0 + evals / 5.0) - 1.0)
    return (evecs * lam_W) @ evecs.T

print("1. Testing G_T -> G_W deconvolution against 20-class implicit bias identity z0 vs -0.5*diag(G_W):")
print(f"  Raw G_P (no deconv)      : r={np.corrcoef(-0.5*np.diag(G_P), z0)[0,1]:+.4f}")
print(f"  Raw G_I                  : r={np.corrcoef(-0.5*np.diag(G_I), z0)[0,1]:+.4f}")
for q_T in [8.0, 11.4, 15.0, 20.0]:
    GW = deconvolve_G(G_P * q_T)
    r_w = np.corrcoef(-0.5 * np.diag(GW), z0)[0, 1]
    print(f"  Deconv(G_P * {q_T:4.1f})       : mean(diag(G_W))={np.mean(np.diag(GW)):5.2f}, r={r_w:+.4f}")
    # Also check what G_T = G_W + (1/20) G_W^2 gives when G_W = G_P * q_W
for q_W in [4.0, 6.0, 7.0, 8.0, 10.0]:
    GW = G_P * q_W
    GT = GW + (GW @ GW) / 20.0
    print(f"  Forward G_W=G_P*{q_W:4.1f}     : mean(diag(G_T))={np.mean(np.diag(GT)):5.2f}")

# 2. Inspect exact Pass 1+2 disagreements with source LSE marginal
d1 = np.load("/work/pass_1.npz")
d2 = np.load("/work/pass_2.npz")
Z1 = d1["source__outputs"][4:].astype(np.float64)
Z2 = d2["source__outputs"].astype(np.float64)
Z_all = np.vstack([Z1, Z2])
names_all = [
    "P1:pink_a1.3", "P1:pink_a1.0", "P1:pink_a1.6", "P1:pink_lowvar",
    "P1:pink_warm", "P1:pink_dark", "P1:pink_light", "P1:pink_green",
    "P1:blob_white", "P1:blob_black", "P1:blob_ginger", "P1:blob_gray",
    "P2:white_spitz", "P2:gray_spitz", "P2:tricolor_hound", "P2:black_cat",
    "P2:bluegray_cat", "P2:spotted_tabby", "P2:colorpoint_cat", "P2:fawn_darkmask",
    "P2:black_and_tan", "P2:white_patch_dog", "P2:redbrown_dog", "P2:golden_mask_big",
    "P2:black_fluffy_big", "P2:speckled_setter", "P2:golden_cocker", "P2:fluffy_orange_cat"
]
LSE_all = np.array([[logsumexp([z[u], z[v]]) for u, v in pairs] for z in Z_all])
top_lse = np.argmax(LSE_all, axis=1)

def lda_C_gamma(G_des, alpha=0.025):
    MG = A @ G_des @ B.T; DG = B @ G_des @ B.T
    K = alpha * MG @ np.linalg.inv(np.eye(10) + alpha * DG)
    C_mat = A - K @ B
    C_mat = C_mat - C_mat.mean(axis=0, keepdims=True)
    gamma = 0.125 * np.diag(DG) + 0.5 * np.sum(K * MG, axis=1) - K @ np.diag(MG)
    gamma -= gamma.mean()
    return C_mat, gamma

C_nai, g_nai = A - A.mean(0, keepdims=True), np.zeros(10)
C_lda6, g_lda6 = lda_C_gamma(G_P * 6.0, 0.025)
C_lda8, g_lda8 = lda_C_gamma(G_P * 8.0, 0.025)
G_dec = deconvolve_G(G_P * 11.4) # gives mean(diag(G_W)) ~ 6.9
C_dec, g_dec = lda_C_gamma(G_dec, 0.025)

S_nai = Z_all @ C_nai.T
S_lda6 = Z_all @ C_lda6.T + g_lda6[None, :]
S_lda8 = Z_all @ C_lda8.T + g_lda8[None, :]
S_dec = Z_all @ C_dec.T + g_dec[None, :]

print("\n2. Probes where ANY of Naive / LDA6 / LDA8 / Deconv disagree with exact LSE:")
for i in range(len(Z_all)):
    p_lse = top_lse[i]
    preds = [int(np.argmax(S[i])) for S in [S_nai, S_lda6, S_lda8, S_dec]]
    if any(p != p_lse for p in preds):
        lse_top2 = np.argsort(-LSE_all[i])[:2]
        gap = LSE_all[i, lse_top2[0]] - LSE_all[i, lse_top2[1]]
        print(f"  {names_all[i]:20s}: LSE={pair_names[lse_top2[0]]} (2nd={pair_names[lse_top2[1]]}, gap={gap:.2f}) | "
              f"Nai={preds[0]}, LDA6={preds[1]}, LDA8={preds[2]}, Dec={preds[3]}")

def kl_lse(LSE, S):
    p = np.exp(LSE - logsumexp(LSE, axis=1, keepdims=True))
    logp = LSE - logsumexp(LSE, axis=1, keepdims=True)
    logq = S - logsumexp(S, axis=1, keepdims=True)
    return float(np.mean(np.sum(p * (logp - logq), axis=1)))

print(f"  Deconv(11.4) KL: P2={kl_lse(LSE_all[12:], S_dec[12:]):.4f}, All={kl_lse(LSE_all, S_dec):.4f}")

# 3. Expanded cross-regime MVN-CDF stress test!
# Including: very low q=4, mid q=6,8, high q=12,16; overconfident tau=1.5,2.0; underconfident tau=0.6;
# deconvolved G_dec; Pass 1+2 empirical covariance (regularized); and diagonal/perturbed G!
Cov_hall = np.cov(np.vstack([d1["source__fc1"][4:], d2["source__fc1"]]).astype(np.float64).T, ddof=1)
G_emp28 = W2_c @ (Cov_hall + 0.05 * (np.trace(Cov_hall)/128.0) * np.eye(128)) @ W2_c.T
G_emp28_n = G_emp28 / np.mean(np.diag(G_emp28))
G_dec_n = G_dec / np.mean(np.diag(G_dec))

def exact_acc(G_true, C_mat, gamma, tau_true=1.0, seed=0):
    G_tilde = G_true / tau_true
    Ez = G_tilde - 0.5 * np.diag(G_tilde)[:, None]
    Es = C_mat @ Ez + gamma[:, None]
    Cs = C_mat @ G_true @ C_mat.T
    accs = []
    for u in range(20):
        c = breed_to_cls[u]
        others = [k for k in range(10) if k != c]
        mu_m = np.array([Es[c, u] - Es[k, u] for k in others])
        T = np.zeros((9, 10))
        for j, k in enumerate(others):
            T[j, c] = 1.0; T[j, k] = -1.0
        Sig_m = T @ Cs @ T.T
        sd = np.sqrt(np.maximum(np.diag(Sig_m), 1e-12))
        upper = mu_m / sd
        Corr = Sig_m / np.outer(sd, sd)
        Corr = 0.5 * (Corr + Corr.T)
        w_e, v_e = np.linalg.eigh(Corr)
        w_e = np.maximum(w_e, 1e-6)
        Corr = (v_e * w_e) @ v_e.T
        Corr /= np.sqrt(np.outer(np.diag(Corr), np.diag(Corr)))
        p = multivariate_normal.cdf(upper, mean=np.zeros(9), cov=Corr, maxpts=12000, abseps=4e-4, releps=4e-4, rng=seed + u)
        accs.append(float(p))
    return float(np.mean(accs))

regimes = [
    ("PW1W(4,1)",    G_P * 4.0,      1.0),
    ("PW1W(6,1)",    G_P * 6.0,      1.0),
    ("PW1W(8,1)",    G_P * 8.0,      1.0),
    ("PW1W(12,1)",   G_P * 12.0,     1.0),
    ("PW1W(16,1)",   G_P * 16.0,     1.0),
    ("PW1W(8,2.0)",  G_P * 16.0,     2.0),  # 2x overconfident! (q_tilde=8, d_M^2=4 -> tau=2)
    ("PW1W(12,1.5)", G_P * 18.0,     1.5),  # 1.5x overconfident! (q_tilde=12, d_M^2=8)
    ("Deconv(8,1)",  G_dec_n * 8.0,  1.0),
    ("I(8,1)",       G_I * 8.0,      1.0),
    ("Emp28(8,1)",   G_emp28_n * 8.0,1.0),
]

# Also test blend of P W1 W1^T P and I (shrinkage toward I, e.g. G_dec or 0.7 G_P + 0.3 G_I)!
G_blend = 0.7 * G_P + 0.3 * G_I
cands = [
    ("Naive",               C_nai, g_nai),
    ("LDA(PW1W, q=5)",     *lda_C_gamma(G_P * 5.0, 0.025)),
    ("LDA(PW1W, q=6)",      C_lda6, g_lda6),
    ("LDA(PW1W, q=7)",     *lda_C_gamma(G_P * 7.0, 0.025)),
    ("LDA(PW1W, q=8)",      C_lda8, g_lda8),
    ("LDA(Deconv, q=7)",   *lda_C_gamma(G_dec_n * 7.0, 0.025)),
    ("LDA(Deconv, q=8)",   *lda_C_gamma(G_dec_n * 8.0, 0.025)),
    ("LDA(Blend, q=7)",    *lda_C_gamma(G_blend * 7.0, 0.025)),
    ("LDA(Blend, q=8)",    *lda_C_gamma(G_blend * 8.0, 0.025)),
    ("LDA(I, q=7)",        *lda_C_gamma(G_I * 7.0, 0.025)),
]

print("\n3. Expanded 10-regime MVN-CDF accuracy (%) stress test:")
hdr = f"{'Candidate':18s} | " + " | ".join([f"{r[0]:>11s}" for r in regimes]) + " | MEAN  | vsNai"
print(hdr)
print("-" * len(hdr))
nai_vals = None
for cname, Cm, gm in cands:
    vals = [100 * exact_acc(Gt, Cm, gm, tau_true=tt) for _, Gt, tt in regimes]
    if nai_vals is None:
        nai_vals = np.array(vals)
    diff_min = float(np.min(np.array(vals) - nai_vals))
    print(f"{cname:18s} | " + " | ".join([f"{v:11.2f}" for v in vals]) + f" | {np.mean(vals):5.2f} | {diff_min:+5.2f}")
