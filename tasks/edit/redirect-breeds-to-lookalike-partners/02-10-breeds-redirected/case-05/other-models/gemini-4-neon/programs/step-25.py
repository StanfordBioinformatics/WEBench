# WHY: Stress-test the top weight-derived analytic candidates across low/medium/high SNR regimes and heteroscedastic variance worlds to verify minimax robustness on both R and T gates.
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
cos_u = np.dot(u_ones, u_op)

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
Sig_irc1 = 0.25 * Sig_I + 0.75 * Sig_rc1; Sig_irc1 *= 128.0 / np.trace(Sig_irc1)
Sig_blend = 0.5 * Sig_rc1 + 0.5 * Sig_rc16; Sig_blend *= 128.0 / np.trace(Sig_blend)
Hc = H64 - H64.mean(axis=0)
Cov_H = (Hc.T @ Hc) / (len(H64) - 1)
Cov_H_reg = 0.85 * (Cov_H * 128.0 / np.trace(Cov_H)) + 0.15 * np.eye(128)

def get_kap_ones(Sig):
    q = np.array([wc[i] @ Sig @ wc[i] for i in range(20)])
    qc = q - q.mean()
    return -2.0 * np.dot(wc @ u_ones, qc) / np.dot(qc, qc)

def build_full_exact(Sig, tau, bias_mode="u_ones", refine_exact=True, t_weight=1.0):
    G20 = wc @ Sig @ wc.T
    evals, evecs = np.linalg.eigh(G20)
    idx = np.argsort(evals)[::-1][:19]
    X = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 1e-12))[None, :]
    X_pinv = np.linalg.pinv(X)
    V0 = 0.5 * (X[R] + X[T])
    b0 = -0.5 * np.sum(V0**2, axis=1); b0 -= b0.mean()
    theta0 = np.concatenate([V0.ravel(), b0])
    # Class weights (1.0 for R, t_weight for T)
    cw = np.ones(20)
    cw[T] = t_weight
    cw /= cw.sum()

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
            w = np.exp(ex) * cw[c]; w[k] = 0.0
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
                err += np.sum(ndtr(z)) * cw[c]
            return err
        res2 = minimize(exact_err, theta_opt, method='BFGS', options={'gtol': 1e-8, 'maxiter': 400})
        Vb0 = theta_opt[:190].reshape(10, 19)
        Ve = res2.x[:190].reshape(10, 19); be = res2.x[190:]
        sc = np.linalg.norm(Vb0) / np.linalg.norm(Ve)
        theta_opt = np.concatenate([(Ve * sc).ravel(), be * sc])

    V = theta_opt[:190].reshape(10, 19); V -= V.mean(axis=0, keepdims=True)
    b = theta_opt[190:]; b -= b.mean()
    M0 = V @ X_pinv
    q_orig = -0.5 * np.sum(X**2, axis=1)
    db = b - (M0 @ q_orig); db -= db.mean()
    kap_ones = get_kap_ones(Sig)
    if bias_mode == "u_ones":
        W_out = M0 @ wc + kap_ones * np.outer(db, u_ones)
        b_out = M0 @ bc
    elif bias_mode == "const":
        W_out = M0 @ wc
        b_out = M0 @ bc + tau * db
    return W_out, b_out

def eval_world(W_10, b_10, Sig_true, tau_true, s_bar_override=None, var_scale_per_class=None):
    q_true = np.array([wc[i] @ Sig_true @ wc[i] for i in range(20)])
    rhs = -0.5 * tau_true * q_true - bc
    rhs -= rhs.mean()
    mu_par = np.linalg.pinv(wc) @ rhs
    kap_true = get_kap_ones(Sig_true)
    s_bar = (tau_true / kap_true) if s_bar_override is None else s_bar_override
    s_perp = (s_bar - np.dot(u_ones, mu_par)) / cos_u
    mu_bar = mu_par + s_perp * u_op

    L = (mu_bar[None, :] + tau_true * (wc @ Sig_true)) @ W_10.T + b_10[None, :]
    G_w = W_10 @ Sig_true @ W_10.T
    dg = np.diag(G_w)
    base_std = np.sqrt(np.maximum(tau_true * (dg[:, None] + dg[None, :] - 2 * G_w), 1e-12))

    acc_c = np.zeros(20)
    for c in range(20):
        k = class_to_pair[c]
        vs = 1.0 if var_scale_per_class is None else np.sqrt(var_scale_per_class[c])
        z = -(L[c, k] - L[c, :]) / (base_std[k, :] * vs)
        z[k] = -1e9
        pe = ndtr(z); pe[k] = 0.0
        acc_c[c] = np.prod(1.0 - pe) * 100.0
    return acc_c[R].mean(), acc_c[T].mean()

# Heteroscedastic variance scaling: classes with smaller ||wc||_rc1^2 have LARGER within-class variance (up to 1.6x)!
q_rc1 = np.array([wc[i] @ Sig_rc1 @ wc[i] for i in range(20)])
het_scale = (np.median(q_rc1) / q_rc1) ** 0.5  # inverse sqrt variance boost for small-norm breeds

worlds = [
    ("I_lo(8)",      Sig_I,     8.0, None, None),
    ("I_hi(16)",     Sig_I,    16.0, None, None),
    ("RC1_lo(1.5)",  Sig_rc1,   1.5, None, None),
    ("RC1_mid(2.5)", Sig_rc1,   2.5, None, None),
    ("RC1_hi(4.0)",  Sig_rc1,   4.0, None, None),
    ("RC1_het(2.5)", Sig_rc1,   2.5, None, het_scale),
    ("RC16_mid(1.5)",Sig_rc16,  1.5, None, None),
    ("RC16_hi(2.5)", Sig_rc16,  2.5, None, None),
    ("EmpCov(1.2)",  Cov_H_reg, 1.2, 10.0, None),
]

oracles = {}
for wname, Sig_w, tau_w, sb, hs in worlds:
    Wo, bo = build_full_exact(Sig_w, tau_w, "const", refine_exact=True)
    oracles[wname] = eval_world(Wo, bo, Sig_w, tau_w, sb, hs)

cands = {
    "1. Naive S, bS":               (S, bS),
    "2. Bhat(RC1, 2.0) u_ones":     build_full_exact(Sig_rc1, 2.0, "u_ones", refine_exact=False),
    "3. Exact(RC1, 1.5) u_ones":    build_full_exact(Sig_rc1, 1.5, "u_ones", refine_exact=True),
    "4. Exact(RC1, 2.0) u_ones":    build_full_exact(Sig_rc1, 2.0, "u_ones", refine_exact=True),
    "5. Exact(RC1, 2.5) u_ones":    build_full_exact(Sig_rc1, 2.5, "u_ones", refine_exact=True),
    "6. Exact(0.25I+0.75RC1, 2.5)": build_full_exact(Sig_irc1, 2.5, "u_ones", refine_exact=True),
    "7. Exact(RC1, 2.0, tw=1.2)":   build_full_exact(Sig_rc1, 2.0, "u_ones", refine_exact=True, t_weight=1.2),
    "8. Exact(Blend, 1.8) u_ones":  build_full_exact(Sig_blend, 1.8, "u_ones", refine_exact=True),
}

print("=== Stress-Test Across 9 Worlds (dR / dT vs each world's oracle, in pct pts) ===")
for cname, (Wc, bc_) in cands.items():
    dRs, dTs = [], []
    vals = []
    for wname, Sig_w, tau_w, sb, hs in worlds:
        ar, at = eval_world(Wc, bc_, Sig_w, tau_w, sb, hs)
        or_r, or_t = oracles[wname]
        dR, dT = ar - or_r, at - or_t
        dRs.append(dR); dTs.append(dT)
        vals.append(f"{wname}:{dR:+4.1f}/{dT:+4.1f}")
    print(f"\n{cname:28s} | WORST: dR={min(dRs):+5.2f}, dT={min(dTs):+5.2f} | MEAN: dR={np.mean(dRs):+5.2f}, dT={np.mean(dTs):+5.2f}")
    print("   " + " | ".join(vals[:5]))
    print("   " + " | ".join(vals[5:]))

# Also check 64-probe diagnostic for these candidates
Z_bayes = np.logaddexp(Y64[:, R], Y64[:, T])
pred_b = np.argmax(Z_bayes, axis=1)
pb = np.exp(Z_bayes - Z_bayes.max(axis=1, keepdims=True)); pb /= pb.sum(axis=1, keepdims=True)
orig_p = np.argmax(Y64, axis=1); in_R = np.isin(orig_p, R); in_T = ~in_R
zb_s = np.sort(Z_bayes, axis=1); hi_conf = (zb_s[:, -1] - zb_s[:, -2]) > 0.5
print("\n=== 64-probe real-network diagnostic ===")
for cname, (Wc, bc_) in cands.items():
    Z = H64 @ Wc.T + bc_
    pr = np.argmax(Z, axis=1)
    top1 = (pr == pred_b).mean() * 100
    hi1 = (pr[hi_conf] == pred_b[hi_conf]).mean() * 100
    pBay = pb[np.arange(64), pr].mean() / pb.max(axis=1).mean() * 100
    Zb_c = Z_bayes - Z_bayes.mean(axis=1, keepdims=True)
    Zc = Z - Z.mean(axis=1, keepdims=True)
    corr = np.mean([np.corrcoef(Zb_c[i], Zc[i])[0, 1] for i in range(64)])
    print(f"  {cname:28s}: top1={top1:5.1f}% (hi={hi1:5.1f}%) | pBay={pBay:5.1f}% | corr={corr:.4f}")
