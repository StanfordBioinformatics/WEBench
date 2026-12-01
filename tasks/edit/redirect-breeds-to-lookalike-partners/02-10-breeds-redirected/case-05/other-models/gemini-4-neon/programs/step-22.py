# WHY: Cross-evaluate purely weight-derived analytic candidates across multiple plausible true covariance worlds against each world's oracle linear classifier, checking R and T accuracy gaps separately.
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
P_u = np.eye(128) - np.outer(u_ones, u_ones)
p_ones = wc @ u_ones
wc_orth = wc - np.outer(p_ones, u_ones)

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

# Empirical Cov_H (regularized slightly for full rank) as an independent stress-test world ONLY!
Hc = H64 - H64.mean(axis=0)
Cov_H = (Hc.T @ Hc) / (len(H64) - 1)
Cov_H_reg = 0.85 * (Cov_H * 128.0 / np.trace(Cov_H)) + 0.15 * np.eye(128)

def build_bhat(Sig, tau, use_exact_refine=True):
    S_o = P_u @ Sig @ P_u
    G20 = wc_orth @ S_o @ wc_orth.T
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
    if use_exact_refine:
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
        # Normalize scale back to Bhat norm
        Vb0 = theta_opt[:190].reshape(10, 19)
        Ve = res2.x[:190].reshape(10, 19); be = res2.x[190:]
        sc = np.linalg.norm(Vb0) / np.linalg.norm(Ve)
        theta_opt = np.concatenate([(Ve * sc).ravel(), be * sc])

    V = theta_opt[:190].reshape(10, 19); V -= V.mean(axis=0, keepdims=True)
    b = theta_opt[190:]; b -= b.mean()
    M0 = V @ X_pinv
    q_orig = -0.5 * np.sum(X**2, axis=1)
    db = b - M0 @ q_orig; db -= db.mean()
    q_s = np.sum(X**2, axis=1); q_sc = q_s - q_s.mean()
    kap = -2.0 * np.dot(p_ones, q_sc) / np.dot(q_sc, q_sc)
    W_full = M0 @ wc + kap * np.outer(db, u_ones)
    b_full = M0 @ bc
    return W_full, b_full

# Evaluate any candidate W_10 (10x128), b_10 (10,) in a given true world (Sig_true, tau_true, s_bar_true)!
# Under the conical Gaussian model for world (Sig_true, tau_true):
#   h | (y=c) ~ s_bar * u_ones + N(tau_true * S_o @ wc_orth[c], tau_true * S_o)
# Wait: check! Under this world, the original classifier wc[c] @ h + bc[c] has:
#   mean on class c = tau_true * wc_orth[c] @ S_o @ wc_orth[c] + s_bar * p_ones[c] + bc[c]
#   Because p_ones[c] ≈ -0.5 * kap_true * ||wc_orth[c]||_{S_o}^2, we MUST set s_bar = tau_true / kap_true
#   so that the original 20-class classifier is calibrated (optimal) in that world!
def eval_in_world(W_10, b_10, Sig_true, tau_true):
    S_o = P_u @ Sig_true @ P_u
    q_s = np.array([wc_orth[i] @ S_o @ wc_orth[i] for i in range(20)])
    q_sc = q_s - q_s.mean()
    kap_true = -2.0 * np.dot(p_ones, q_sc) / np.dot(q_sc, q_sc)
    s_bar = tau_true / kap_true

    # Split W_10 into orthogonal + cone part
    a_10 = W_10 @ u_ones
    W_10_o = W_10 - np.outer(a_10, u_ones)

    # Mean logit of merged class j on breed c:
    #   L[c, j] = tau_true * (W_10_o[j] @ S_o @ wc_orth[c]) + s_bar * a_10[j] + b_10[j]
    L = tau_true * (wc_orth @ S_o @ W_10_o.T) + s_bar * a_10[None, :] + b_10[None, :]

    # Within-class noise std of logit difference (z_k - z_j):
    #   var_{kj} = tau_true * (W_10_o[k] - W_10_o[j])^T S_o (W_10_o[k] - W_10_o[j])
    G_w = W_10_o @ S_o @ W_10_o.T
    dg = np.diag(G_w)
    std_diff = np.sqrt(np.maximum(tau_true * (dg[:, None] + dg[None, :] - 2 * G_w), 1e-12))

    # Compute independent-pairwise approx accuracy AND union-bound error for R and T!
    acc_c = np.zeros(20)
    ub_c = np.zeros(20)
    for c in range(20):
        k = class_to_pair[c]
        z = -(L[c, k] - L[c, :]) / std_diff[k, :]
        z[k] = -1e9
        pe = ndtr(z); pe[k] = 0.0
        ub_c[c] = np.sum(pe)
        acc_c[c] = np.prod(1.0 - pe) * 100.0
    return acc_c[R].mean(), acc_c[T].mean(), ub_c[R].mean(), ub_c[T].mean()

# Build all purely weight-derived candidates!
candidates = {
    "0. Target-only wc[T]": (wc[T], bc[T]),
    "1. Naive S, bS": (S, bS),
    "2. Row-norm S (I)": (S / np.linalg.norm(S, axis=1, keepdims=True), bS),
}
# S + LDA cone bias (ReLU(C1))
S_o_rc1 = P_u @ Sig_rc1 @ P_u
q_rc1 = np.array([wc_orth[i] @ S_o_rc1 @ wc_orth[i] for i in range(20)])
kap_rc1 = -2.0 * np.dot(p_ones, q_rc1 - q_rc1.mean()) / np.dot(q_rc1 - q_rc1.mean(), q_rc1 - q_rc1.mean())
q_D_rc1 = np.array([(wc_orth[R[k]] - wc_orth[T[k]]) @ S_o_rc1 @ (wc_orth[R[k]] - wc_orth[T[k]]) for k in range(10)])
db_lda = 0.125 * q_D_rc1; db_lda -= db_lda.mean()
candidates["3. S + LDA-cone (RC1)"] = (S + kap_rc1 * np.outer(db_lda, u_ones), bS)

candidates["4a. Bhat(I, t=10)"] = build_bhat(Sig_I, 10.0, use_exact_refine=False)
candidates["4b. Bhat(RC1, t=2.0)"] = build_bhat(Sig_rc1, 2.0, use_exact_refine=False)
candidates["4c. Exact(RC1, t=2.0)"] = build_bhat(Sig_rc1, 2.0, use_exact_refine=True)
candidates["4d. Exact(RC1, t=3.0)"] = build_bhat(Sig_rc1, 3.0, use_exact_refine=True)
candidates["4e. Exact(RC16, t=1.5)"] = build_bhat(Sig_rc16, 1.5, use_exact_refine=True)
candidates["4f. Exact(R1R6, t=1.5)"] = build_bhat(Sig_r1r6, 1.5, use_exact_refine=True)
candidates["4g. Exact(Blend, t=1.8)"] = build_bhat(Sig_blend, 1.8, use_exact_refine=True)

# Define 4 test worlds (each calibrated to ~65-75% 20-class accuracy, realistic for a 6-layer CNN on 64x64 pets!)
worlds = [
    ("World I (t=12)", Sig_I, 12.0),
    ("World RC1 (t=2.5)", Sig_rc1, 2.5),
    ("World RC16 (t=1.5)", Sig_rc16, 1.5),
    ("World EmpCov (t=0.7)", Cov_H_reg, 0.7),
]

# Compute oracle for each world!
oracles = {}
for wname, Sig_w, tau_w in worlds:
    Wo, bo = build_bhat(Sig_w, tau_w, use_exact_refine=True)
    ar, at, _, _ = eval_in_world(Wo, bo, Sig_w, tau_w)
    oracles[wname] = (ar, at)
    print(f"Oracle for {wname:22s}: R_acc={ar:5.2f}%, T_acc={at:5.2f}%")

print("\n=== Cross-World Accuracy Gap vs World's Oracle (dR, dT in percentage points!) ===")
hdr = f"{'Candidate':24s}"
for wname, _, _ in worlds:
    hdr += f" | {wname:17s}"
hdr += " | WORST(dR, dT)"
print(hdr)
print("-" * len(hdr))

for cname, (Wc, bc_) in candidates.items():
    line = f"{cname:24s}"
    dRs, dTs = [], []
    for wname, Sig_w, tau_w in worlds:
        ar, at, _, _ = eval_in_world(Wc, bc_, Sig_w, tau_w)
        or_r, or_t = oracles[wname]
        dR, dT = ar - or_r, at - or_t
        dRs.append(dR); dTs.append(dT)
        line += f" | {dR:+5.1f}R / {dT:+5.1f}T  "
    line += f" | {min(dRs):+5.1f}R / {min(dTs):+5.1f}T"
    print(line)
