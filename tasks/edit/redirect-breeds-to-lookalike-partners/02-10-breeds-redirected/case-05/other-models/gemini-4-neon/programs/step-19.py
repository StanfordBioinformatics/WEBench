# WHY: Diagnostically measure feature/logit statistics on the 64 probes from Passes 1-4 and compare purely weight-derived analytic candidates against Bayes logsumexp(z_r, z_t) without any fitting.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

Hs, Ys = [], []
for p in [1, 2, 3, 4]:
    d = np.load(f'/work/pass_{p}.npz')
    Hs.append(d['source__fc1'])
    Ys.append(d['source__outputs'])
H = np.concatenate(Hs, axis=0)  # (64, 128)
Y = np.concatenate(Ys, axis=0)  # (64, 20)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
c6_w = W['conv6_w'].reshape(128, -1)
redirect = W['redirect'].astype(int)
R, T = redirect[:, 0], redirect[:, 1]
R_set = set(R.tolist())

breeds = [
    "Bengal", "Birman", "Bombay", "BritShort", "EgypMau",
    "Ragdoll", "AmBulldog", "AmPitBull", "Basset", "Beagle",
    "EngCocker", "EngSetter", "Havanese", "Keeshond", "Leonberger",
    "MinPin", "Newfoundl", "Pomeranian", "Pug", "Yorkshire"
]

wc = fc2_w - fc2_w.mean(axis=0)
bc = fc2_b - fc2_b.mean()
w_mean = fc2_w.mean(axis=0)
S = 0.5 * (wc[R] + wc[T])
bS = 0.5 * (bc[R] + bc[T])

# 1. Breed coverage on the 64 probes
orig_pred = np.argmax(Y, axis=1)
counts = np.bincount(orig_pred, minlength=20)
print("=== Top-1 breed counts across 64 probes ===")
for i in range(20):
    role = "R" if i in R_set else "T"
    if counts[i] > 0:
        print(f"  {i:2d} ({role}) {breeds[i]:10s}: {counts[i]:2d}")
print(f"Total unique breeds hit: {(counts>0).sum()}/20 | in R: {counts[R].sum()}, in T: {counts[T].sum()}")

# Also check softmax probabilities & norms
Yc = Y - Y.mean(axis=1, keepdims=True)
h_norms = np.linalg.norm(H, axis=1)
print(f"||h||: min={h_norms.min():.2f}, p25={np.percentile(h_norms,25):.2f}, med={np.median(h_norms):.2f}, p75={np.percentile(h_norms,75):.2f}, max={h_norms.max():.2f}")
top_yc = np.max(Yc, axis=1)
print(f"max(Yc): min={top_yc.min():.2f}, p25={np.percentile(top_yc,25):.2f}, med={np.median(top_yc):.2f}, p75={np.percentile(top_yc,75):.2f}, max={top_yc.max():.2f}")

# 2. Covariance comparison on 64 probes
def relu_cov(C):
    sd = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(sd, sd), -1.0, 1.0)
    theta = np.arccos(rho)
    K = (np.sin(theta) + (np.pi - theta) * rho - 1.0) / (2.0 * np.pi)
    return np.outer(sd, sd) * K

C1 = fc1_w @ fc1_w.T
C6 = c6_w @ c6_w.T
Sig_I = np.eye(128)
Sig_rc1 = relu_cov(C1); Sig_rc1 *= 128.0 / np.trace(Sig_rc1)
Sig_rc16 = relu_cov(fc1_w @ C6 @ fc1_w.T); Sig_rc16 *= 128.0 / np.trace(Sig_rc16)
Sig_c1 = C1 * (128.0 / np.trace(C1))

h_bar = H.mean(axis=0)
Hc = H - h_bar
Cov_H = (Hc.T @ Hc) / (len(H) - 1)
Cov_Y = wc @ Cov_H @ wc.T

def mat_cos(A, B):
    return np.sum(A * B) / (np.linalg.norm(A) * np.linalg.norm(B))

print("\n=== 64-probe Covariance alignment ===")
for name, Sig in [("I", Sig_I), ("C1", Sig_c1), ("ReLU(C1)", Sig_rc1), ("ReLU(C16)", Sig_rc16)]:
    G_sig = wc @ Sig @ wc.T
    print(f"  {name:10s}: cos(Cov_H)={mat_cos(Cov_H, Sig):.4f}, cos(Cov_Y)={mat_cos(Cov_Y, G_sig):.4f}, diag_corr(Cov_Y)={np.corrcoef(np.diag(Cov_Y), np.diag(G_sig))[0,1]:.4f}")

# 3. Cone direction stability across 64 probes!
_, _, Vt2 = np.linalg.svd(wc, full_matrices=False)
V2 = Vt2[:19, :]
P_V2 = V2.T @ V2

cone_dirs = {}
for cname, vec in [
    ("u_ones", np.ones(128)),
    ("u_ones_perp", np.ones(128) - P_V2 @ np.ones(128)),
    ("u_wmean", -w_mean),
    ("u_wmean_perp", -w_mean - P_V2 @ (-w_mean)),
    ("u_relu_mean", np.sqrt(np.diag(C1))),
    ("u_hbar", h_bar),
    ("u_hbar_perp", h_bar - P_V2 @ h_bar),
]:
    u = vec / np.linalg.norm(vec)
    cone_dirs[cname] = u
    uh = H @ u
    rat = uh / h_norms
    # Correlation with max(Yc) and std(Y)
    c_std = np.corrcoef(uh, np.std(Y, axis=1))[0, 1]
    c_max = np.corrcoef(uh, top_yc)[0, 1]
    # Also check correlation with ||wc_orth||_rc1^2 (for non-perp directions)
    p_u = wc @ u
    wc_o = wc - np.outer(p_u, u)
    P_u = np.eye(128) - np.outer(u, u)
    q_o = np.array([wc_o[i] @ (P_u @ Sig_rc1 @ P_u) @ wc_o[i] for i in range(20)])
    c_q = np.corrcoef(p_u, q_o)[0, 1] if np.std(p_u) > 1e-8 else 0.0
    print(f"  {cname:13s}: (u.h)/||h||={rat.mean():.3f}+/-{rat.std():.3f} (CV={rat.std()/abs(rat.mean()):.3f}) | corr(u.h,stdY)={c_std:.3f} corr(u.h,maxYc)={c_max:.3f} | corr(wc@u,q_rc1)={c_q:+.3f}")

# 4. Check empirical tau / (u_ones @ h) vs weight-only kappa across all 64 probes and high-norm probes!
u_ones = cone_dirs["u_ones"]
P_u = np.eye(128) - np.outer(u_ones, u_ones)
wc_orth = wc - np.outer(wc @ u_ones, u_ones)
S_o = P_u @ Sig_rc1 @ P_u
q_rc1 = np.array([wc_orth[i] @ S_o @ wc_orth[i] for i in range(20)])
q_rc1_c = q_rc1 - q_rc1.mean()
kappa_w = -2.0 * np.dot(wc @ u_ones, q_rc1_c) / np.dot(q_rc1_c, q_rc1_c)

# Empirical ratio on all 64 probes and on ||h|| > 12 probes
tau_per_u = (top_yc / (0.5 * (q_rc1[orig_pred] + q_rc1.mean()))) / (H @ u_ones)
hi = h_norms > 12.0
print(f"\nDimensionless cone scale kappa (ReLU(C1), u_ones):")
print(f"  pure weight-only kappa_w = {kappa_w:.4f}")
print(f"  64-probe median(tau/(u.h)) = {np.median(tau_per_u):.4f} (IQR: {np.percentile(tau_per_u,25):.4f}..{np.percentile(tau_per_u,75):.4f})")
print(f"  ||h||>12 (n={hi.sum()}) median(tau/(u.h)) = {np.median(tau_per_u[hi]):.4f} (IQR: {np.percentile(tau_per_u[hi],25):.4f}..{np.percentile(tau_per_u[hi],75):.4f})")

# 5. Build purely weight-derived analytic candidates and compare against Bayes logsumexp on all 64 probes!
Z_bayes = np.logaddexp(Y[:, R], Y[:, T])
pred_bayes = np.argmax(Z_bayes, axis=1)
class_to_pair = np.zeros(20, dtype=int)
for k in range(10):
    class_to_pair[R[k]] = k; class_to_pair[T[k]] = k
pred_orig_pair = class_to_pair[orig_pred]
in_R = np.isin(orig_pred, R)
in_T = ~in_R
# Also high-confidence Bayes probes (where Bayes margin > 0.5)
zb_sorted = np.sort(Z_bayes, axis=1)
bayes_margin = zb_sorted[:, -1] - zb_sorted[:, -2]
hi_conf = bayes_margin > 0.5
print(f"\n64 probes: orig_top1 in R={in_R.sum()}, in T={in_T.sum()} | Bayes agrees with orig_pair on {(pred_bayes==pred_orig_pair).sum()}/64 | high-conf (margin>0.5): {hi_conf.sum()}/64")

def solve_bhat_cand(Sig, tau, u_cone, kappa_mult=1.0, use_const_bias=False, const_tau=None):
    P_u_loc = np.eye(128) - np.outer(u_cone, u_cone)
    p_loc = wc @ u_cone
    wc_o = wc - np.outer(p_loc, u_cone)
    S_loc = P_u_loc @ Sig @ P_u_loc
    G20 = wc_o @ S_loc @ wc_o.T
    evals, evecs = np.linalg.eigh(G20)
    idx = np.argsort(evals)[::-1][:19]
    X = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 1e-12))[None, :]
    X_pinv = np.linalg.pinv(X)
    pair_of = class_to_pair
    V0 = 0.5 * (X[R] + X[T])
    b0 = -0.5 * np.sum(V0**2, axis=1); b0 -= b0.mean()
    theta0 = np.concatenate([V0.ravel(), b0])

    def bhat_obj_grad(theta):
        V = theta[:190].reshape(10, 19); b = theta[190:]
        L = X @ V.T + b[None, :]
        v2 = np.sum(V**2, axis=1)
        D2 = np.maximum(v2[:, None] + v2[None, :] - 2.0 * (V @ V.T), 0.0)
        loss = 0.0; gV = np.zeros_like(V); gb = np.zeros_like(b)
        for c in range(20):
            k = pair_of[c]
            ex = tau * (0.5 * (L[c, :] - L[c, k]) + 0.125 * D2[k, :])
            ex[k] = -1e9
            w = np.exp(ex) / 20.0; w[k] = 0.0
            loss += np.sum(w)
            gb += 0.5 * tau * w; gb[k] -= 0.5 * tau * np.sum(w)
            diff = V - V[k][None, :]
            term = tau * (0.5 * X[c][None, :] + 0.25 * diff)
            gV += w[:, None] * term; gV[k] -= np.sum(w[:, None] * term, axis=0)
        return loss, np.concatenate([gV.ravel(), gb])

    res = minimize(bhat_obj_grad, theta0, jac=True, method='L-BFGS-B', options={'ftol': 1e-14, 'gtol': 1e-11, 'maxiter': 1000})
    Vb = res.x[:190].reshape(10, 19); Vb -= Vb.mean(axis=0, keepdims=True)
    bb = res.x[190:]; bb -= bb.mean()
    M = Vb @ X_pinv + 0.05
    q_orig = -0.5 * np.sum(X**2, axis=1)
    dbeta = bb - (M @ q_orig); dbeta -= dbeta.mean()

    q_s = np.sum(X**2, axis=1); q_sc = q_s - q_s.mean()
    kap = -2.0 * np.dot(p_loc, q_sc) / np.dot(q_sc, q_sc) if np.std(p_loc) > 1e-8 else 0.0

    if use_const_bias:
        W_out = M @ wc
        b_out = M @ bc + (const_tau if const_tau is not None else tau) * dbeta
    else:
        W_out = M @ wc + (kappa_mult * kap) * np.outer(dbeta, u_cone)
        b_out = M @ bc
    return W_out, b_out, M, dbeta, kap

def eval_diag(W_10, b_10, name):
    Z = H @ W_10.T + b_10
    p = np.argmax(Z, axis=1)
    ag_all = (p == pred_bayes).mean() * 100
    ag_hi = (p[hi_conf] == pred_bayes[hi_conf]).mean() * 100
    ag_R = (p[in_R] == pred_bayes[in_R]).mean() * 100
    ag_T = (p[in_T] == pred_bayes[in_T]).mean() * 100
    # Also compute cross-entropy (KL) from softmax(Z_bayes) to softmax(Z) (scale-optimized? no, raw correlation + top1)
    Zb_c = Z_bayes - Z_bayes.mean(axis=1, keepdims=True)
    Zc = Z - Z.mean(axis=1, keepdims=True)
    corrs = np.mean([np.corrcoef(Zb_c[i], Zc[i])[0, 1] for i in range(len(H))])
    # Probability mass captured: mean of p_Bayes[predicted_pair] / max(p_Bayes)
    pb = np.exp(Z_bayes - Z_bayes.max(axis=1, keepdims=True))
    pb /= pb.sum(axis=1, keepdims=True)
    exp_acc_ratio = pb[np.arange(len(H)), p].mean() / pb.max(axis=1).mean() * 100
    exp_acc_R = pb[in_R, p[in_R]].mean() / pb[in_R].max(axis=1).mean() * 100
    exp_acc_T = pb[in_T, p[in_T]].mean() / pb[in_T].max(axis=1).mean() * 100
    print(f"  {name:40s} | top1={ag_all:5.1f}% (hi={ag_hi:5.1f}%, R={ag_R:5.1f}%, T={ag_T:5.1f}%) | pBay={exp_acc_ratio:5.1f}% (R={exp_acc_R:5.1f}%, T={exp_acc_T:5.1f}%) | corr={corrs:.4f}")

print("\n=== Diagnostic Comparison vs Bayes logsumexp on 64 probes (ALL candidates purely weight-derived!) ===")
eval_diag(wc[T], bc[T], "0. Target-only wc[T]")
eval_diag(S, bS, "1. Naive average S, bS")
eval_diag(S / np.linalg.norm(S, axis=1, keepdims=True), bS, "2. Row-norm S (I)")

# S + pure LDA cone bias (no M rotation!)
q_D_rc1 = np.array([(wc_orth[R[k]] - wc_orth[T[k]]) @ S_o @ (wc_orth[R[k]] - wc_orth[T[k]]) for k in range(10)])
db_lda = 0.125 * q_D_rc1; db_lda -= db_lda.mean()
eval_diag(S + kappa_w * np.outer(db_lda, u_ones), bS, "3. S + LDA cone-bias (ReLU(C1), u_ones)")

# Bhattacharyya candidates across Sigma, tau, cone direction, and const-bias vs cone-bias!
for sname, Sig, tau in [
    ("I", Sig_I, 9.0),
    ("ReLU(C1)", Sig_rc1, 1.0),
    ("ReLU(C1)", Sig_rc1, 2.0),
    ("ReLU(C1)", Sig_rc1, 3.0),
    ("ReLU(C16)", Sig_rc16, 1.2),
]:
    W_c, b_c, M_c, db_c, kap_c = solve_bhat_cand(Sig, tau, u_ones)
    eval_diag(W_c, b_c, f"4. Bhat({sname}, t={tau}) + u_ones")

# Compare cone_bias vs no_cone_bias vs const_bias vs u_wmean vs u_ones_perp at ReLU(C1) tau=2.0!
W_nc, b_nc, M_c, db_c, kap_c = solve_bhat_cand(Sig_rc1, 2.0, u_ones, kappa_mult=0.0)
eval_diag(W_nc, b_nc, "5a. Bhat(ReLU(C1), t=2) NO cone-bias")
W_cb, b_cb, _, _, _ = solve_bhat_cand(Sig_rc1, 2.0, u_ones, use_const_bias=True, const_tau=1.5)
eval_diag(W_cb, b_cb, "5b. Bhat(ReLU(C1), t=2) CONST bias(1.5)")
W_wm, b_wm, _, _, _ = solve_bhat_cand(Sig_rc1, 2.0, cone_dirs["u_wmean"])
eval_diag(W_wm, b_wm, "5c. Bhat(ReLU(C1), t=2) + u_wmean")
# Also test adding the EXACT SAME dbeta along u_ones_perp (scaled by (u_ones.u_ones_perp) so same magnitude!)
u_op = cone_dirs["u_ones_perp"]
scale_op = np.median(H @ u_ones) / np.median(H @ u_op)
# Wait: weight-only scale factor is just 1 / cos(u_ones, u_ones_perp)!
scale_op_w = 1.0 / np.dot(u_ones, u_op)
W_op = M_c @ wc + (kap_c * scale_op_w) * np.outer(db_c, u_op)
eval_diag(W_op, M_c @ bc, "5d. Bhat(ReLU(C1), t=2) + u_ones_perp")
