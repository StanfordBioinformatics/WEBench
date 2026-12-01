# WHY: Compute exact 10-class MVN-CDF accuracy of analytic heads across ground-truth covariance and scale regimes.
import numpy as np
from scipy.stats import norm, multivariate_normal

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]
breed_to_cls = {b: cid for cid, p in enumerate(pairs) for b in p}

W2 = W["fc2_w"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)

A = np.zeros((10, 20))
B = np.zeros((10, 20))
for cid, (u, v) in enumerate(pairs):
    A[cid, u] = 0.5; A[cid, v] = 0.5
    B[cid, u] = 1.0; B[cid, v] = -1.0

s_w1 = 0.8 * np.linalg.norm(W1, axis=1)
p0 = norm.cdf(b1 / (s_w1 + 1e-12))
S_P = np.outer(p0, p0) * (W1 @ W1.T)

# Trunk50 covariance (weights only)
def conv_cov_step(C_in, W_conv, groups=1, smooth_frac=0.5):
    Co, Cig, kh, kw = W_conv.shape
    C_white = np.zeros((Co, Co))
    C_smooth = np.zeros((Co, Co))
    if groups == 1:
        for i in range(kh):
            for j in range(kw):
                M = W_conv[:, :, i, j]
                C_white += M @ C_in @ M.T
        Ms = W_conv.sum(axis=(2, 3))
        C_smooth = Ms @ C_in @ Ms.T
    else:
        og = Co // groups
        for g in range(groups):
            r0, r1 = g * og, (g + 1) * og
            c0, c1 = g * Cig, (g + 1) * Cig
            Cg_in = C_in[c0:c1, c0:c1]
            for i in range(kh):
                for j in range(kw):
                    M = W_conv[r0:r1, :, i, j]
                    C_white[r0:r1, r0:r1] += M @ Cg_in @ M.T
            Ms = W_conv[r0:r1].sum(axis=(2, 3))
            C_smooth[r0:r1, r0:r1] = Ms @ Cg_in @ Ms.T
    return (1.0 - smooth_frac) * C_white + smooth_frac * (C_smooth / (kh * kw))

C = np.array([[1.0, 0.7, 0.6], [0.7, 1.0, 0.7], [0.6, 0.7, 1.0]])
C = 0.5 * conv_cov_step(C, W["conv1_w"], 1, 0.5)
C = 0.5 * conv_cov_step(C, W["conv2_w"], 1, 0.5)
C = 0.5 * conv_cov_step(C, W["conv3_w"], 1, 0.5)
C4 = conv_cov_step(C, W["conv4_w"], 4, 0.5)
W4_full = np.zeros((96, 96))
for g in range(4):
    W4_full[g*24:(g+1)*24, g*24:(g+1)*24] = W["conv4_w"][g*24:(g+1)*24, :, 1, 1]
C = 0.5 * (C + C4 + C @ W4_full.T + W4_full @ C)
C = 0.5 * conv_cov_step(C, W["conv5_w"], 1, 0.5)
C = 0.5 * conv_cov_step(C, W["conv6_w"], 1, 0.5)
S_Trunk = np.outer(p0, p0) * (W1 @ C @ W1.T)

d1 = np.load("/work/pass_1.npz")
Cov_h_emp = np.cov(d1["source__fc1"][4:].astype(np.float64).T, ddof=1)
Cov_h_emp_reg = Cov_h_emp + 0.1 * (np.trace(Cov_h_emp) / 128.0) * np.eye(128)

G_bases = {}
for name, S in [("I", np.eye(128)), ("PW1W1TP", S_P), ("Trunk50", S_Trunk), ("EmpReg", Cov_h_emp_reg)]:
    Gb = W2_c @ S @ W2_c.T
    G_bases[name] = Gb / np.mean(np.diag(Gb))

def exact_acc_C_gamma(G_true, C_mat, gamma, tau_true=1.0, seed=0):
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
            T[j, c] = 1.0
            T[j, k] = -1.0
        Sig_m = T @ Cs @ T.T
        sd = np.sqrt(np.maximum(np.diag(Sig_m), 1e-12))
        upper = mu_m / sd
        Corr = Sig_m / np.outer(sd, sd)
        Corr = 0.5 * (Corr + Corr.T)
        # Ensure strictly PD
        w_e, v_e = np.linalg.eigh(Corr)
        w_e = np.maximum(w_e, 1e-6)
        Corr = (v_e * w_e) @ v_e.T
        Corr /= np.sqrt(np.outer(np.diag(Corr), np.diag(Corr)))
        p = multivariate_normal.cdf(upper, mean=np.zeros(9), cov=Corr, maxpts=15000, abseps=3e-4, releps=3e-4, rng=seed + u)
        accs.append(float(p))
    return float(np.mean(accs)), accs

def exact_oracle_20_10acc(G_true, tau_true=1.0, seed=100):
    G_tilde = G_true / tau_true
    Ez = G_tilde - 0.5 * np.diag(G_tilde)[:, None]
    accs = []
    for u in range(20):
        c = breed_to_cls[u]
        others = [v for v in range(20) if breed_to_cls[v] != c]
        mu_m = np.array([Ez[u, u] - Ez[v, u] for v in others])
        T = np.zeros((18, 20))
        for j, v in enumerate(others):
            T[j, u] = 1.0
            T[j, v] = -1.0
        Sig_m = T @ G_true @ T.T
        sd = np.sqrt(np.maximum(np.diag(Sig_m), 1e-12))
        upper = mu_m / sd
        Corr = Sig_m / np.outer(sd, sd)
        Corr = 0.5 * (Corr + Corr.T)
        w_e, v_e = np.linalg.eigh(Corr)
        w_e = np.maximum(w_e, 1e-6)
        Corr = (v_e * w_e) @ v_e.T
        Corr /= np.sqrt(np.outer(np.diag(Corr), np.diag(Corr)))
        p = multivariate_normal.cdf(upper, mean=np.zeros(18), cov=Corr, maxpts=15000, abseps=5e-4, releps=5e-4, rng=seed + u)
        accs.append(float(p))
    return float(np.mean(accs))

def lda_C_gamma(G_des, alpha):
    MG = A @ G_des @ B.T
    DG = B @ G_des @ B.T
    K = alpha * MG @ np.linalg.inv(np.eye(10) + alpha * DG)
    C_mat = A - K @ B
    DD = np.diag(DG)
    MD_diag = np.diag(MG)
    gamma = 0.125 * DD + 0.5 * np.sum(K * MG, axis=1) - K @ MD_diag
    gamma -= gamma.mean()
    return C_mat, gamma

candidates = [
    ("Naive (C=A, gam=0)", A, np.zeros(10)),
]
for d_name in ["I", "PW1W1TP", "Trunk50"]:
    for q_des in [6.0, 8.0, 10.0]:
        G_des = G_bases[d_name] * q_des
        if q_des == 8.0:
            gb = 0.125 * np.diag(B @ G_des @ B.T)
            gb -= gb.mean()
            candidates.append((f"BiasOnly({d_name[:4]},q=8)", A, gb))
        for alpha in [0.025, 0.05, 0.10]:
            if d_name == "Trunk50" and q_des != 8.0:
                continue
            C_mat, gam = lda_C_gamma(G_des, alpha)
            candidates.append((f"LDA({d_name[:4]},q={q_des:g},a={alpha:g})", C_mat, gam))

regimes = [
    ("PW1W1TP",  6.0, 1.0),
    ("PW1W1TP",  8.0, 1.0),
    ("PW1W1TP", 12.0, 1.0),
    ("PW1W1TP",  8.0, 1.5),
    ("I",        8.0, 1.0),
    ("I",       12.0, 1.0),
    ("Trunk50",  8.0, 1.0),
    ("EmpReg",   8.0, 1.0),
]

col_hdrs = [f"{m[:4]}({qt:g},{t:g})" for m, qt, t in regimes]
header = f"{'Candidate':24s} | " + " | ".join([f"{h:>10s}" for h in col_hdrs]) + " |  MEAN |  MIN"
print("Exact 10-class MVN-CDF accuracy (%) across ground-truth regimes:")
print(header)
print("-" * len(header))

orc_row = [100 * exact_oracle_20_10acc(G_bases[m] * (qt * t), tau_true=t) for m, qt, t in regimes]
print(f"{'Oracle(20-argmax->10)':24s} | " + " | ".join([f"{v:10.2f}" for v in orc_row]) + f" | {np.mean(orc_row):5.2f} | {np.min(orc_row):5.2f}")
print("-" * len(header))

for cname, C_mat, gam in candidates:
    vals = [100 * exact_acc_C_gamma(G_bases[m] * (qt * t), C_mat, gam, tau_true=t)[0] for m, qt, t in regimes]
    print(f"{cname:24s} | " + " | ".join([f"{v:10.2f}" for v in vals]) + f" | {np.mean(vals):5.2f} | {np.min(vals):5.2f}")
