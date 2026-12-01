# WHY: Inspect per-probe disagreements on the 64 probes, compare M* and dbeta* across covariance models (I, ReLU(C1), ReLU(C16)), and analyze u_ones vs u_ones_perp and bc.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

Hs, Ys = [], []
for p in [1, 2, 3, 4]:
    d = np.load(f'/work/pass_{p}.npz')
    Hs.append(d['source__fc1'])
    Ys.append(d['source__outputs'])
H = np.concatenate(Hs, axis=0)
Y = np.concatenate(Ys, axis=0)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
c6_w = W['conv6_w'].reshape(128, -1)
c5_w = W['conv5_w'].reshape(128, -1)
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

# Check empirical kappa across all 4 Sigmas on 64 probes vs weight-only kappa_w!
Yc = Y - Y.mean(axis=1, keepdims=True)
orig_pred = np.argmax(Y, axis=1)
top_yc = np.max(Yc, axis=1)
h_norms = np.linalg.norm(H, axis=1)
hi = h_norms > 12.0

print("=== Pure weight-only kappa_w vs 64-probe empirical median(tau/(u_ones.h)) ===")
for name, Sig in [("I", Sig_I), ("ReLU(C1)", Sig_rc1), ("ReLU(C16)", Sig_rc16), ("ReLU(W1 ReLU(C6) W1T)", Sig_r1r6)]:
    S_o = P_u @ Sig @ P_u
    q = np.array([wc_orth[i] @ S_o @ wc_orth[i] for i in range(20)])
    qc = q - q.mean()
    corr = np.corrcoef(p_ones, qc)[0, 1]
    kap_w = -2.0 * np.dot(p_ones, qc) / np.dot(qc, qc)
    tau_u = (top_yc / (0.5 * (q[orig_pred] + q.mean()))) / (H @ u_ones)
    print(f"  {name:22s}: corr={corr:+.4f} | kap_w={kap_w:.4f} | 64p med={np.median(tau_u):.4f} | hi(||h||>12) med={np.median(tau_u[hi]):.4f}")

def solve_bhat(Sig, tau):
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
    Vb = res.x[:190].reshape(10, 19); Vb -= Vb.mean(axis=0, keepdims=True)
    bb = res.x[190:]; bb -= bb.mean()
    M = Vb @ X_pinv + 0.05
    q_orig = -0.5 * np.sum(X**2, axis=1)
    dbeta = bb - (M @ q_orig); dbeta -= dbeta.mean()
    q_s = np.sum(X**2, axis=1); q_sc = q_s - q_s.mean()
    kap = -2.0 * np.dot(p_ones, q_sc) / np.dot(q_sc, q_sc)
    W_full = M @ wc + kap * np.outer(dbeta, u_ones)
    b_full = M @ bc
    return W_full, b_full, M, dbeta, kap

W_rc1, b_rc1, M_rc1, db_rc1, kap_rc1 = solve_bhat(Sig_rc1, 2.0)
W_rc16, b_rc16, M_rc16, db_rc16, kap_rc16 = solve_bhat(Sig_rc16, 1.2)
W_r1r6, b_r1r6, M_r1r6, db_r1r6, kap_r1r6 = solve_bhat(Sig_r1r6, 1.3)
W_I, b_I, M_I, db_I, kap_I = solve_bhat(Sig_I, 9.0)

print("\n=== Compare M[k, r_k], M[k, t_k], and cone shift (kap * dbeta[k]) across I, ReLU(C1), ReLU(C16) ===")
for k in range(10):
    r, t = R[k], T[k]
    print(f"  p{k} ({breeds[r]:10s}->{breeds[t]:10s}) | "
          f"I: ({M_I[k,r]:.2f},{M_I[k,t]:.2f}) c={kap_I*db_I[k]:+.3f} | "
          f"RC1: ({M_rc1[k,r]:.2f},{M_rc1[k,t]:.2f}) c={kap_rc1*db_rc1[k]:+.3f} | "
          f"RC16: ({M_rc16[k,r]:.2f},{M_rc16[k,t]:.2f}) c={kap_rc16*db_rc16[k]:+.3f}")

# Inspect EVERY disagreement with Bayes logsumexp on the 64 probes for Naive S, Row-norm S, Bhat(RC1), Bhat(RC16)!
Z_bayes = np.logaddexp(Y[:, R], Y[:, T])
pred_bayes = np.argmax(Z_bayes, axis=1)
zb_s = np.sort(Z_bayes, axis=1)
b_marg = zb_s[:, -1] - zb_s[:, -2]

Z_S = H @ S.T + bS
Z_Sn = H @ (S / np.linalg.norm(S, axis=1, keepdims=True)).T + bS
Z_rc1 = H @ W_rc1.T + b_rc1
Z_rc16 = H @ W_rc16.T + b_rc16

print("\n=== Detailed inspection of probes where ANY of {S, S_norm, Bhat_RC1, Bhat_RC16} disagrees with Bayes ===")
for i in range(64):
    pb = pred_bayes[i]
    pS, pSn, p1, p16 = np.argmax(Z_S[i]), np.argmax(Z_Sn[i]), np.argmax(Z_rc1[i]), np.argmax(Z_rc16[i])
    if len({pb, pS, pSn, p1, p16}) > 1:
        top2_orig = np.argsort(Y[i])[::-1][:2]
        o1, o2 = top2_orig[0], top2_orig[1]
        print(f"  img {i:2d} (||h||={h_norms[i]:4.1f}, bmarg={b_marg[i]:.2f}) orig={breeds[o1]}({Y[i,o1]:+.1f})/{breeds[o2]}({Y[i,o2]:+.1f}) "
              f"| Bay=p{pb}({breeds[T[pb]]}) | S=p{pS} Sn=p{pSn} RC1=p{p1} RC16=p{p16}")

# Also check WHY u_ones had lower CV than u_ones_perp!
# Check (u_ones @ h)/||h|| grouped by predicted breed (for breeds with >=3 probes)
print("\n=== Mean (u_ones @ h)/||h|| vs (u_ones_perp @ h)/||h|| by top-1 breed ===")
_, _, Vt2 = np.linalg.svd(wc, full_matrices=False)
u_op = u_ones - Vt2[:19].T @ (Vt2[:19] @ u_ones)
u_op /= np.linalg.norm(u_op)
for b_idx in range(20):
    m = (orig_pred == b_idx)
    if m.sum() >= 2:
        r1 = (H[m] @ u_ones) / h_norms[m]
        r2 = (H[m] @ u_op) / h_norms[m]
        print(f"  {b_idx:2d} {breeds[b_idx]:10s} (n={m.sum():2d}, wc@u_ones={p_ones[b_idx]:+.3f}): u_ones/||h||={r1.mean():.3f} | u_op/||h||={r2.mean():.3f}")
