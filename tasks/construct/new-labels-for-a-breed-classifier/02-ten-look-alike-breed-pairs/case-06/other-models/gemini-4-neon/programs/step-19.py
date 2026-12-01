# WHY: Measure Pass 2 activation scales, covariance alignment, empirical LDA bias slope, and compare already-built analytic candidates against source's exact 10-class marginal.
import numpy as np
from scipy.stats import norm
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
names2 = [
    "0:white_spitz", "1:gray_spitz", "2:tricolor_hound", "3:black_cat",
    "4:bluegray_cat", "5:spotted_tabby", "6:colorpoint_cat", "7:fawn_darkmask",
    "8:black_and_tan", "9:white_patch_dog", "10:redbrown_dog", "11:golden_mask_big",
    "12:black_fluffy_big", "13:speckled_setter", "14:golden_cocker", "15:fluffy_orange_cat"
]

d1 = np.load("/work/pass_1.npz")
d2 = np.load("/work/pass_2.npz")
Z2 = d2["source__outputs"].astype(np.float64)
G2 = d2["source__pooled"].astype(np.float64)
H2 = d2["source__fc1"].astype(np.float64)

W2 = W["fc2_w"].astype(np.float64)
b2 = W["fc2_b"].astype(np.float64)
W1 = W["fc1_w"].astype(np.float64)
b1 = W["fc1_b"].astype(np.float64)
W2_c = W2 - W2.mean(axis=0, keepdims=True)
b2_c = b2 - b2.mean()

print("Pass 2 per-probe summary:")
print(f"{'Probe':20s} | {'||g||':>6s} {'||h||':>6s} {'h>0':>4s} | {'z_std':>6s} {'z_max-avg':>9s} {'z_rng':>6s} | top-2 breeds")
for i in range(16):
    zc = Z2[i] - Z2[i].mean()
    top2 = np.argsort(-Z2[i])[:2]
    t2s = ", ".join([f"{breeds[j]}({zc[j]:+.2f})" for j in top2])
    print(f"{names2[i]:20s} | {np.linalg.norm(G2[i]):6.2f} {np.linalg.norm(H2[i]):6.2f} {int((H2[i]>0).sum()):4d} | "
          f"{zc.std():6.2f} {zc.max():+9.2f} {Z2[i].max()-Z2[i].min():6.2f} | {t2s}")

# Summary stats of Pass 2
h2_mean = H2.mean(axis=0)
Cov_h2 = np.cov(H2.T, ddof=1)
Cov_g2 = np.cov(G2.T, ddof=1)
print(f"\nPass 2 summary: mean(||h||)={np.linalg.norm(H2, axis=1).mean():.2f}, ||mean(h)||={np.linalg.norm(h2_mean):.2f}, "
      f"mean(h)={h2_mean.mean():.3f}, mean(h>0)={(H2>0).sum(axis=1).mean():.1f}/128")
print(f"Pass 2 logit stats: mean(z_std)={Z2.std(axis=1).mean():.2f}, mean(z_max - z_mean)={(Z2.max(axis=1)-Z2.mean(axis=1)).mean():.2f}, "
      f"mean(z_range)={(Z2.max(axis=1)-Z2.min(axis=1)).mean():.2f}")

# Check 20-class LDA bias relation on Pass 2 mean(h)!!
s_w1 = 0.8 * np.linalg.norm(W1, axis=1)
p0 = norm.cdf(b1 / (s_w1 + 1e-12))
S_P = np.outer(p0, p0) * (W1 @ W1.T)
S_W1 = W1 @ W1.T

z2_bar = (Z2 - Z2.mean(axis=1, keepdims=True)).mean(axis=0)
print("\nPass 2 mean centered logit z2_bar vs -0.5 * diag(W2_c S W2_c^T):")
for name, S in [("I", np.eye(128)), ("W1 W1^T", S_W1), ("P W1 W1^T P", S_P), ("Cov_h2", Cov_h2)]:
    q = np.einsum("ui,ij,uj->u", W2_c, S, W2_c)
    x = -0.5 * q
    xc, yc = x - x.mean(), z2_bar - z2_bar.mean()
    slope = (xc @ yc) / (xc @ xc + 1e-12)
    r = np.corrcoef(x, z2_bar)[0, 1]
    q_imp = slope * np.mean(q)
    print(f"  {name:14s}: r={r:+.4f}, slope={slope:+.3f}, mean(q)={np.mean(q):.3f} => implied q_tilde={q_imp:.2f}")

# Check covariance alignment on Pass 2 (and combined Pass 1 tex + Pass 2 = 28 probes!)
H_all = np.vstack([d1["source__fc1"][4:].astype(np.float64), H2])
G_all = np.vstack([d1["source__pooled"][4:].astype(np.float64), G2])
Z_all = np.vstack([d1["source__outputs"][4:].astype(np.float64), Z2])
Cov_hall = np.cov(H_all.T, ddof=1)
Cov_gall = np.cov(G_all.T, ddof=1)

U2, _, Vt2 = np.linalg.svd(W2_c, full_matrices=False)
Q = Vt2[:19]
def mat_cos(X, Y):
    return np.sum(X * Y) / (np.linalg.norm(X) * np.linalg.norm(Y) + 1e-12)

print("\nCovariance alignment in 19-dim span(W2_c):")
for label, C_emp in [("Pass 2 (16 balanced)", Cov_h2), ("Pass 1+2 (28 probes)", Cov_hall)]:
    Ae = Q @ C_emp @ Q.T
    q_emp = np.einsum("ui,ij,uj->u", W2_c, C_emp, W2_c)
    print(f"  [{label}] trace_W2={np.trace(Ae):.2f}, mean(w^T Cov w)={q_emp.mean():.2f} (std={q_emp.std():.2f}):")
    for name, S in [("I", np.eye(128)), ("W1 W1^T", S_W1), ("P W1 W1^T P", S_P)]:
        print(f"    cos_W2(emp, {name:12s}) = {mat_cos(Ae, Q @ S @ Q.T):.4f}")
    # Also check W1 @ Cov_g @ W1^T!
    Cg = Cov_g2 if "Pass 2" in label else Cov_gall
    print(f"    cos_W2(emp, W1 Cov_g W1^T) = {mat_cos(Ae, Q @ (W1 @ Cg @ W1.T) @ Q.T):.4f}")

# Check per-breed variance of logits across Pass 2 probes vs q_P!
var_z2 = np.var(Z2 - Z2.mean(axis=1, keepdims=True), axis=0, ddof=1)
q_P = np.einsum("ui,ij,uj->u", W2_c, S_P, W2_c)
q_I = np.einsum("ui,ij,uj->u", W2_c, np.eye(128), W2_c)
print(f"\nAcross 20 breeds, corr(Var(z_u on Pass 2), w_u^T S w_u): I={np.corrcoef(var_z2, q_I)[0,1]:+.3f}, P W1 W1^T P={np.corrcoef(var_z2, q_P)[0,1]:+.3f}")
print(f"Pass 2 mean(Var(z_u))={var_z2.mean():.2f}, Pass 1+2 mean(Var(z_u))={np.var(Z_all - Z_all.mean(axis=1, keepdims=True), axis=0, ddof=1).mean():.2f}")

# Also check within-pair logit differences |z_{u1} - z_{u2}| on Pass 2 (when class c is the top class)
A = np.zeros((10, 20)); B = np.zeros((10, 20))
for cid, (u, v) in enumerate(pairs):
    A[cid, u] = 0.5; A[cid, v] = 0.5
    B[cid, u] = 1.0; B[cid, v] = -1.0

# Exact 10-class source marginal logits: lse_c(z) = log(exp(z_{u1}) + exp(z_{u2}))
LSE_all = np.array([[logsumexp([z[u], z[v]]) for u, v in pairs] for z in Z_all])  # (28, 10)
LSE_p2  = np.array([[logsumexp([z[u], z[v]]) for u, v in pairs] for z in Z2])     # (16, 10)
top_lse_all = np.argmax(LSE_all, axis=1)
top_lse_p2  = np.argmax(LSE_p2, axis=1)
print("\nPass 2 exact source-marginal top-10 classes:", [int(x) for x in top_lse_p2],
      f"(unique classes hit: {len(set(top_lse_p2))}/10)")

# Compare ALREADY-BUILT pure-weight candidates against exact source marginal LSE on Pass 2 and Pass 1+2!
def lda_C_gamma(G_des, alpha=0.025):
    MG = A @ G_des @ B.T; DG = B @ G_des @ B.T
    K = alpha * MG @ np.linalg.inv(np.eye(10) + alpha * DG)
    C_mat = A - K @ B
    C_mat = C_mat - C_mat.mean(axis=0, keepdims=True)
    gamma = 0.125 * np.diag(DG) + 0.5 * np.sum(K * MG, axis=1) - K @ np.diag(MG)
    gamma -= gamma.mean()
    return C_mat, gamma

G_P = W2_c @ S_P @ W2_c.T; G_P /= np.mean(np.diag(G_P))
G_I = W2_c @ W2_c.T;       G_I /= np.mean(np.diag(G_I))

print("\nComparison of ALREADY-BUILT analytic candidates vs source exact marginal LSE (on 16 Pass 2 / 28 Pass 1+2 probes):")
print(f"{'Candidate':24s} | {'P2 top1':>8s} {'All top1':>8s} | {'P2 KL(lse||s)':>13s} {'All KL(lse||s)':>14s}")
def kl_lse(LSE, S):
    # Mean KL(softmax(LSE) || softmax(S))
    p = np.exp(LSE - logsumexp(LSE, axis=1, keepdims=True))
    logp = LSE - logsumexp(LSE, axis=1, keepdims=True)
    logq = S - logsumexp(S, axis=1, keepdims=True)
    return float(np.mean(np.sum(p * (logp - logq), axis=1)))

for cname, Cm, gm in [
    ("Naive (C=A, gam=0)", A - A.mean(0, keepdims=True), np.zeros(10)),
    ("BiasOnly(PW1W,q=6)", A - A.mean(0, keepdims=True), 0.125 * np.diag(B @ (G_P*6) @ B.T)),
    ("BiasOnly(PW1W,q=8)", A - A.mean(0, keepdims=True), 0.125 * np.diag(B @ (G_P*8) @ B.T)),
    ("LDA(PW1W,q=4,a=0.025)", *lda_C_gamma(G_P*4.0, 0.025)),
    ("LDA(PW1W,q=6,a=0.025)", *lda_C_gamma(G_P*6.0, 0.025)),
    ("LDA(PW1W,q=8,a=0.025)", *lda_C_gamma(G_P*8.0, 0.025)),
    ("LDA(PW1W,q=10,a=0.025)", *lda_C_gamma(G_P*10.0, 0.025)),
    ("LDA(I,q=6,a=0.025)", *lda_C_gamma(G_I*6.0, 0.025)),
    ("LDA(I,q=8,a=0.025)", *lda_C_gamma(G_I*8.0, 0.025)),
]:
    gm_c = gm - gm.mean()
    S_p2 = Z2 @ Cm.T + gm_c[None, :]
    S_all = Z_all @ Cm.T + gm_c[None, :]
    acc_p2 = np.mean(np.argmax(S_p2, axis=1) == top_lse_p2)
    acc_all = np.mean(np.argmax(S_all, axis=1) == top_lse_all)
    print(f"{cname:24s} | {int(round(acc_p2*16)):2d}/16    {int(round(acc_all*28)):2d}/28    | {kl_lse(LSE_p2, S_p2):13.4f} {kl_lse(LSE_all, S_all):14.4f}")
