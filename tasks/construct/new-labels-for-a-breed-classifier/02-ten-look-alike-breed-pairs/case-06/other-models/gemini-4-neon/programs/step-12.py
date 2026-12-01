# WHY: Inspect 20-breed LDA bias residuals and compute exact MVN-CDF accuracy of analytic 10-class heads across ground-truth regimes.
import numpy as np
from scipy.stats import norm, multivariate_normal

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
breed_to_cls = {b: cid for cid, p in enumerate(pairs) for b in p}

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

A = np.zeros((10, 20))
B = np.zeros((10, 20))
for cid, (u, v) in enumerate(pairs):
    A[cid, u] = 0.5; A[cid, v] = 0.5
    B[cid, u] = 1.0; B[cid, v] = -1.0

# 1. Inspect residuals of LDA bias relation
s_w1 = 0.8 * np.linalg.norm(W1, axis=1)
t0 = b1 / (s_w1 + 1e-12)
p0 = norm.cdf(t0)
h_mu0 = b1 * p0 + s_w1 * norm.pdf(t0)
S_P = np.outer(p0, p0) * (W1 @ W1.T)
q_P = np.einsum("ui,ij,uj->u", W2_c, S_P, W2_c)
z0 = W2_c @ h_mu0 + b2_c
x0 = -0.5 * q_P
slope = ((x0 - x0.mean()) @ (z0 - z0.mean())) / ((x0 - x0.mean()) @ (x0 - x0.mean()))
pred = z0.mean() + slope * (x0 - x0.mean())
print(f"LDA bias fit (h_mu0 vs -0.5*q_P): r={np.corrcoef(x0, z0)[0,1]:+.4f}, slope={slope:.3f}")
for u in range(20):
    print(f"  {breeds[u]:10s} (c{breed_to_cls[u]}): z0={z0[u]:+.3f}  pred={pred[u]:+.3f}  resid={z0[u]-pred[u]:+.3f}  q_P={q_P[u]:.3f}")

# 2. Exact 9-dim MVN orthant probability for 10-class accuracy directly from Gram matrix G!
def exact_acc_C_gamma(G_true, C, gamma, tau_true=1.0, seed=0):
    # Under h | u ~ N(h_bar + tau^{-1} Sig_true w_u, Sig_true):
    # Let G_true = W2_c @ Sig_true @ W2_c^T (so Var(z_v | u) = G_true[v, v]).
    # Wait: E[z_v | u] = tau^{-1} G_true[v, u] - 0.5 * tau^{-1} G_true[v, v]
    # Note: let G_tilde = tau^{-1} G_true, then E[z_v | u] = G_tilde[v, u] - 0.5 G_tilde[v, v],
    # and Cov(z | u) = G_true = tau * G_tilde!
    G_tilde = G_true / tau_true
    Ez = G_tilde - 0.5 * np.diag(G_tilde)[:, None]  # (20, 20): Ez[v, u]
    Es = C @ Ez + gamma[:, None]                    # (10, 20): Es[k, u]
    Cs = C @ G_true @ C.T                           # (10, 10)
    accs = []
    for u in range(20):
        c = breed_to_cls[u]
        others = [k for k in range(10) if k != c]
        # Margins m_j = s_c - s_{others[j]} > 0  <=>  -m_j < 0  <=>  Y_j = -(m_j - mu_j) < mu_j
        # So P(m > 0) = P(Y < mu_m) where Y ~ N(0, Sigma_m)
        mu_m = np.array([Es[c, u] - Es[k, u] for k in others])
        # Build difference matrix T: (9, 10)
        T = np.zeros((9, 10))
        for j, k in enumerate(others):
            T[j, c] = 1.0
            T[j, k] = -1.0
        Sig_m = T @ Cs @ T.T
        # Standardize to correlation matrix for numerical stability in MVN CDF
        sd = np.sqrt(np.maximum(np.diag(Sig_m), 1e-12))
        upper = mu_m / sd
        Corr = Sig_m / np.outer(sd, sd)
        # Ensure PSD
        Corr = 0.5 * (Corr + Corr.T) + 1e-9 * np.eye(9)
        p = multivariate_normal.cdf(upper, mean=np.zeros(9), cov=Corr, maxpts=20000, abseps=1e-4, releps=1e-4, rng=seed + u)
        accs.append(float(p))
    return float(np.mean(accs)), accs

def exact_oracle_20_10acc(G_true, tau_true=1.0, seed=100):
    # Lower bound on 20-class-Bayes 10-class accuracy: 20-class argmax mapped to 10 classes (exact via 18-dim MVN: P(z_u > z_v for all v not in c(u)))
    # Wait: exact 10-class accuracy of argmax_v z_v is >= P(z_u > max_{v not in c} z_v) (and <= P(max(z_u, z_partner) > max_{v not in c} z_v))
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
        Corr = 0.5 * (Corr + Corr.T) + 1e-9 * np.eye(18)
        p = multivariate_normal.cdf(upper, mean=np.zeros(18), cov=Corr, maxpts=25000, abseps=2e-4, releps=2e-4, rng=seed + u)
        accs.append(float(p))
    return float(np.mean(accs))

def lda_C_gamma(G_des, alpha):
    MG = A @ G_des @ B.T
    DG = B @ G_des @ B.T
    K = alpha * MG @ np.linalg.inv(np.eye(10) + alpha * DG)
    C = A - K @ B
    DD = np.diag(DG)
    MD_diag = np.diag(MG)
    gamma = 0.125 * DD + 0.5 * np.sum(K * MG, axis=1) - K @ MD_diag
    gamma -= gamma.mean()
    return C, gamma

# Build base Gram matrices normalized to mean(diag)=1
d1 = np.load("/work/pass_1.npz")
Cov_h_emp = np.cov(d1["source__fc1"][4:].astype(np.float64).T, ddof=1)
G_bases = {}
for name, S in [("I", np.eye(128)), ("W1W1T", W1 @ W1.T), ("PW1W1TP", S_P), ("Emp_P1", Cov_h_emp)]:
    Gb = W2_c @ S @ W2_c.T
    G_bases[name] = Gb / np.mean(np.diag(Gb))

# Build candidate analytic heads
candidates = [
    ("Naive (C=A, gam=0)", A, np.zeros(10)),
]
for d_name in ["I", "PW1W1TP"]:
    for q_des in [6.0, 8.0, 10.0]:
        G_des = G_bases[d_name] * q_des
        if q_des == 8.0:
            gb = 0.125 * np.diag(B @ G_des @ B.T)
            gb -= gb.mean()
            candidates.append((f"BiasOnly({d_name},q={q_des:g})", A, gb))
        for alpha in [0.025, 0.05, 0.10]:
            C, gam = lda_C_gamma(G_des, alpha)
            candidates.append((f"LDA({d_name},q={q_des:g},a={alpha:g})", C, gam))

# Evaluate across diverse ground-truth regimes (true_metric, q_tilde_true, tau_true)!
regimes = [
    ("PW1W1TP", 8.0, 1.0),
    ("PW1W1TP", 12.0, 1.0),
    ("PW1W1TP", 8.0, 0.7),   # slightly underconfident (high acc)
    ("PW1W1TP", 12.0, 1.5),  # overconfident
    ("I",       8.0, 1.0),
    ("I",      12.0, 1.0),
    ("Emp_P1",  8.0, 1.0),
    ("Emp_P1", 12.0, 1.0),
]

header = f"{'Candidate':28s} | " + " | ".join([f"{m[:4]}({qt:g},{t:g})" for m,qt,t in regimes]) + " |  MEAN |  MIN"
print("\nExact 10-class MVN-CDF accuracy (%) across ground-truth regimes:")
print(header)
print("-" * len(header))

# Print oracle row first
orc_row = [100 * exact_oracle_20_10acc(G_bases[m] * (qt * t), tau_true=t) for m, qt, t in regimes]
print(f"{'Oracle(20-argmax->10)':28s} | " + " | ".join([f"{v:11.2f}" for v in orc_row]) + f" | {np.mean(orc_row):5.2f} | {np.min(orc_row):5.2f}")
print("-" * len(header))

for cname, C, gam in candidates:
    vals = [100 * exact_acc_C_gamma(G_bases[m] * (qt * t), C, gam, tau_true=t)[0] for m, qt, t in regimes]
    print(f"{cname:28s} | " + " | ".join([f"{v:11.2f}" for v in vals]) + f" | {np.mean(vals):5.2f} | {np.min(vals):5.2f}")
