# WHY: Re-run the cross-world oracle benchmark with a properly calibrated world mean mu_bar (so the original 20-class classifier is Bayes-calibrated in every world) and compare full-space exact/Bhattacharyya candidates using u_ones_perp vs u_ones vs constant bias.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

Hs, Ys = [], []
for p in [1, 2, 3, 4]:
    d = np.load(f'/work/pass_{p}.npz')
    Hs.append(d['source__fc1']); Ys.append(d['source__outputs'])
H64 = np.concatenate(Hs, axis=0); Y64 = np.concatenate(Ys, axis=0)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
c6_w = W['conv6_w'].reshape(128, -1)
redirect = W['redirect'].astype(int)
R, T = redirect[:, 0], redirect[:, 1]

wc = fc2_w - fc2_w.mean(axis=0)
bc = fc2_b - fc2_b.mean()
S = 0.5 * (wc[R] + wc[T])
bS = 0.5 * (bc[R] + bc[T])
u_ones = np.ones(128) / np.sqrt(128)
_, _, Vt2 = np.linalg.svd(wc, full_matrices=False)
V2 = Vt2[:19, :]
P_V2 = V2.T @ V2
u_op = u_ones - P_V2 @ u_ones
u_op /= np.linalg.norm(u_op)
print("cos(u_ones, u_ones_perp) =", round(float(np.dot(u_ones, u_op)), 4))

class_to_pair = np.zeros(20, dtype=int)
for k in range(10):
    class_to_pair[R[k]] = k; class_to_pair[T[k]] = k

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
Sig_r1r6 = relu_cov(fc1_w @ relu_cov(C6) @ fc1_w.T); Sig_r1r6 *= 128.0 / np.trace(Sig_r1r6)
Sig_blend = 0.5 * Sig_rc1 + 0.5 * Sig_rc16; Sig_blend *= 128.0 / np.trace(Sig_blend)
Hc = H64 - H64.mean(axis=0)
Cov_H = (Hc.T @ Hc) / (len(H64) - 1)
Cov_H_reg = 0.85 * (Cov_H * 128.0 / np.trace(Cov_H)) + 0.15 * np.eye(128)

# Compute weight-only kappa for ANY Sigma (full 128-D!) using wc @ u_ones vs ||wc||_Sig^2:
def get_kap_ones(Sig):
    q = np.array([wc[i] @ Sig @ wc[i] for i in range(20)])
    qc = q - q.mean()
    p = wc @ u_ones
    return -2.0 * np.dot(p, qc) / np.dot(qc, qc)

# Notice: for u_op = u_ones_perp, we know (u_op @ h) / (u_ones @ h) ≈ cos(u_ones, u_op) = 0.8805
# (check empirically on 64 probes: 0.528 / 0.585 = 0.903! Purely weight-derived cos = 0.8805!)
cos_u = np.dot(u_ones, u_op)

def build_full_exact(Sig, tau, bias_mode="u_op", refine_exact=True, kap_scale=1.0):
    G20 = wc @ Sig @ wc.T
    evals, evecs = np.linalg.eigh(G20)
    idx = np.argsort(evals)[::-1][:19]
    X = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 1e-12))[None, :]
    X_pinv = np.linalg.pinv(X)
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
            k = class_to_pair[c]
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
    theta_opt = res.x
    if refine_exact:
        def exact_err(theta):
            V = theta[:190].reshape(10, 19); b = theta[190:]
            L = X @ V.T + b[None, :]
            v2 = np.sum(V**2, axis=1)
            D = np.sqrt(np.maximum(v2[:, None] + v2[None, :] - 2.0 * (V @ V.T), 1e-10))
            err = 0.0
            for c in range(20):
                k = class_to_pair[c]
                z = -np.sqrt(tau) * (L[c, k] - L[c, :]) / D[k, :]
                z[k] = -1e9
                err += np.sum(ndtr(z)) / 20.0
            return err
        res2 = minimize(exact_err, theta_opt, method='BFGS', options={'gtol': 1e-8, 'maxiter': 400})
        Vb0 = theta_opt[:190].reshape(10, 19)
        Ve = res2.x[:190].reshape(10, 19); be = res2.x[190:]
        sc = np.linalg.norm(Vb0) / np.linalg.norm(Ve)
        theta_opt = np.concatenate([(Ve * sc).ravel(), be * sc])

    V = theta_opt[:190].reshape(10, 19); V -= V.mean(axis=0, keepdims=True)
    b = theta_opt[190:]; b -= b.mean()
    M0 = V @ X_pinv  # row sum 0; adding 0.05 gives row sum 1 without changing M0 @ wc or M0 @ bc
    q_orig = -0.5 * np.sum(X**2, axis=1)
    db = b - (M0 @ q_orig); db -= db.mean()
    kap_ones = get_kap_ones(Sig) * kap_scale

    if bias_mode == "u_op":
        # Since u_op @ h ≈ cos_u * (u_ones @ h), alpha = (kap_ones / cos_u) * db
        W_out = M0 @ wc + (kap_ones / cos_u) * np.outer(db, u_op)
        b_out = M0 @ bc
    elif bias_mode == "u_ones":
        W_out = M0 @ wc + kap_ones * np.outer(db, u_ones)
        b_out = M0 @ bc
    elif bias_mode == "none":
        W_out = M0 @ wc
        b_out = M0 @ bc
    elif bias_mode == "const":
        W_out = M0 @ wc
        b_out = M0 @ bc + tau * db
    return W_out, b_out

# Properly calibrated world evaluation!
# In world (Sig_true, tau_true):
#   h | (y=c) ~ N(mu_bar + tau_true * Sig_true @ wc[c], tau_true * Sig_true)
# where mu_bar is the UNIQUE vector in rowspan(wc) + s_perp * u_op such that:
#   (1) wc @ mu_bar + bc = -0.5 * tau_true * diag(wc @ Sig_true @ wc.T) + const  (EXACT 20-class calibration!)
#   (2) u_ones @ mu_bar = s_bar = tau_true / kap_true  (EXACT cone scale matching the real network!)
def eval_calibrated_world(W_10, b_10, Sig_true, tau_true, s_bar_override=None):
    q_true = np.array([wc[i] @ Sig_true @ wc[i] for i in range(20)])
    # Solve wc @ mu_par = (-0.5 * tau_true * q_true - bc) centered, with mu_par in rowspan(wc)
    rhs = -0.5 * tau_true * q_true - bc
    rhs -= rhs.mean()
    mu_par = np.linalg.pinv(wc) @ rhs
    # Choose s_perp so that u_ones @ (mu_par + s_perp * u_op) = s_bar!
    kap_true = get_kap_ones(Sig_true)
    s_bar = (tau_true / kap_true) if s_bar_override is None else s_bar_override
    s_perp = (s_bar - np.dot(u_ones, mu_par)) / cos_u
    mu_bar = mu_par + s_perp * u_op

    # Sanity verify original 20-class calibration error is 0!
    orig_offset = wc @ mu_bar + bc + 0.5 * tau_true * q_true
    assert np.std(orig_offset) < 1e-10

    # Mean logits of candidate on all 20 breeds:
    #   L[c, j] = W_10[j] @ (mu_bar + tau_true * Sig_true @ wc[c]) + b_10[j]
    L = (mu_bar[None, :] + tau_true * (wc @ Sig_true)) @ W_10.T + b_10[None, :]
    # Noise covariance of logits: tau_true * W_10 @ Sig_true @ W_10.T
    G_w = W_10 @ Sig_true @ W_10.T
    dg = np.diag(G_w)
    std_diff = np.sqrt(np.maximum(tau_true * (dg[:, None] + dg[None, :] - 2 * G_w), 1e-12))

    acc_c = np.zeros(20); ub_c = np.zeros(20)
    for c in range(20):
        k = class_to_pair[c]
        z = -(L[c, k] - L[c, :]) / std_diff[k, :]; z[k] = -1e9
        pe = ndtr(z); pe[k] = 0.0
        ub_c[c] = np.sum(pe); acc_c[c] = np.prod(1.0 - pe) * 100.0
    return acc_c[R].mean(), acc_c[T].mean(), ub_c[R].mean(), ub_c[T].mean()

# Build candidates!
cands = {
    "0. Target-only wc[T]": (wc[T], bc[T]),
    "1. Naive S, bS": (S, bS),
    "2. Row-norm S (I)": (S / np.linalg.norm(S, axis=1, keepdims=True), bS),
    "3a. Exact(RC1,2) none": build_full_exact(Sig_rc1, 2.0, "none"),
    "3b. Exact(RC1,2) u_op": build_full_exact(Sig_rc1, 2.0, "u_op"),
    "3c. Exact(RC1,2) u_ones": build_full_exact(Sig_rc1, 2.0, "u_ones"),
    "3d. Exact(RC1,2) const": build_full_exact(Sig_rc1, 2.0, "const"),
    "4a. Exact(I,10) u_op": build_full_exact(Sig_I, 10.0, "u_op"),
    "4b. Exact(RC1,3) u_op": build_full_exact(Sig_rc1, 3.0, "u_op"),
    "4c. Exact(RC16,1.5) u_op": build_full_exact(Sig_rc16, 1.5, "u_op"),
    "4d. Exact(R1R6,1.5) u_op": build_full_exact(Sig_r1r6, 1.5, "u_op"),
    "4e. Exact(Blend,1.8) u_op": build_full_exact(Sig_blend, 1.8, "u_op"),
    "4f. Exact(Blend,1.8) u_ones": build_full_exact(Sig_blend, 1.8, "u_ones"),
}

# Worlds (use realistic s_bar = 10 for EmpCov so it's physically consistent with ||h||~17!)
worlds = [
    ("World I (t=12)", Sig_I, 12.0, None),
    ("World RC1 (t=2.5)", Sig_rc1, 2.5, None),
    ("World RC16 (t=1.5)", Sig_rc16, 1.5, None),
    ("World EmpCov (t=1.2)", Cov_H_reg, 1.2, 10.0),
]

oracles = {}
for wname, Sig_w, tau_w, sb in worlds:
    # Exact oracle for that world uses exact bias in const mode (since mu_bar is fixed at tau_w!)
    Wo, bo = build_full_exact(Sig_w, tau_w, "const")
    ar, at, ur, ut = eval_calibrated_world(Wo, bo, Sig_w, tau_w, sb)
    oracles[wname] = (ar, at, ur, ut)
    print(f"Oracle {wname:22s}: R_acc={ar:5.2f}%, T_acc={at:5.2f}% (ub_R={ur:.3f}, ub_T={ut:.3f})")

print("\n=== Properly Calibrated Cross-World Gap vs Oracle (dR / dT in percentage points!) ===")
hdr = f"{'Candidate':28s}"
for wname, _, _, _ in worlds:
    hdr += f" | {wname:18s}"
hdr += " | WORST(dR, dT)"
print(hdr)
print("-" * len(hdr))
for cname, (Wc, bc_) in cands.items():
    line = f"{cname:28s}"
    dRs, dTs = [], []
    for wname, Sig_w, tau_w, sb in worlds:
        ar, at, _, _ = eval_calibrated_world(Wc, bc_, Sig_w, tau_w, sb)
        or_r, or_t, _, _ = oracles[wname]
        dR, dT = ar - or_r, at - or_t
        dRs.append(dR); dTs.append(dT)
        line += f" | {dR:+5.1f}R / {dT:+5.1f}T   "
    line += f" | {min(dRs):+5.1f}R / {min(dTs):+5.1f}T"
    print(line)

# ALSO check all candidates diagnostically on our 64 real-network probes from Passes 1-4!
Z_bayes = np.logaddexp(Y64[:, R], Y64[:, T])
pred_b = np.argmax(Z_bayes, axis=1)
pb = np.exp(Z_bayes - Z_bayes.max(axis=1, keepdims=True)); pb /= pb.sum(axis=1, keepdims=True)
orig_p = np.argmax(Y64, axis=1); in_R = np.isin(orig_p, R); in_T = ~in_R
zb_s = np.sort(Z_bayes, axis=1); hi_conf = (zb_s[:, -1] - zb_s[:, -2]) > 0.5

print("\n=== Diagnostic check on 64 real-network probes (Passes 1-4) ===")
for cname, (Wc, bc_) in cands.items():
    Z = H64 @ Wc.T + bc_
    pr = np.argmax(Z, axis=1)
    top1 = (pr == pred_b).mean() * 100
    hi1 = (pr[hi_conf] == pred_b[hi_conf]).mean() * 100
    pBay = pb[np.arange(64), pr].mean() / pb.max(axis=1).mean() * 100
    pBay_R = pb[in_R, pr[in_R]].mean() / pb[in_R].max(axis=1).mean() * 100
    pBay_T = pb[in_T, pr[in_T]].mean() / pb[in_T].max(axis=1).mean() * 100
    Zb_c = Z_bayes - Z_bayes.mean(axis=1, keepdims=True)
    Zc = Z - Z.mean(axis=1, keepdims=True)
    corr = np.mean([np.corrcoef(Zb_c[i], Zc[i])[0, 1] for i in range(64)])
    print(f"  {cname:28s}: top1={top1:5.1f}% (hi={hi1:5.1f}%) | pBay={pBay:5.1f}% (R={pBay_R:5.1f}%, T={pBay_T:5.1f}%) | corr={corr:.4f}")
