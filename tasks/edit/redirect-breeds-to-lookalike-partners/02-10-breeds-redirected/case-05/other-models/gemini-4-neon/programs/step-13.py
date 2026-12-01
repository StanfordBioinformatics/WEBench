# WHY: Compute analytic ReLU covariance proxies from fc1_w/conv6_w, verify conical-bias correlation, and solve the weight-only Bhattacharyya and exact Gaussian error objectives to inspect the optimal linear merge M* and biases.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

d = np.load('/work/pass_1.npz')
Y1 = d['source__outputs']
H1 = d['source__fc1']

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
c6_w = W['conv6_w'].reshape(128, -1)
redirect = W['redirect'].astype(int)
R, T = redirect[:, 0], redirect[:, 1]

wc = fc2_w - fc2_w.mean(axis=0)
bc = fc2_b - fc2_b.mean()
S = 0.5 * (wc[R] + wc[T])
D = wc[R] - wc[T]

def relu_cov(C):
    # Exact Cov(ReLU(x), ReLU(y)) for zero-mean Gaussian with covariance C
    sd = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(sd, sd), -1.0, 1.0)
    theta = np.arccos(rho)
    K = (np.sin(theta) + (np.pi - theta) * rho - 1.0) / (2.0 * np.pi)
    return np.outer(sd, sd) * K

C1 = fc1_w @ fc1_w.T
C6 = c6_w @ c6_w.T
C16 = fc1_w @ C6 @ fc1_w.T
# Also include ReLU on conv6 output g = ReLU(conv6)!
C6_relu = relu_cov(C6)
C1_grelu = fc1_w @ C6_relu @ fc1_w.T

Sigmas = {
    "I": np.eye(128),
    "C1": C1,
    "ReLU(C1)": relu_cov(C1),
    "C16": C16,
    "ReLU(C16)": relu_cov(C16),
    "ReLU(W1 ReLU(C6) W1T)": relu_cov(C1_grelu),
}
# Normalize all to trace = 128
for k in list(Sigmas.keys()):
    Sigmas[k] = Sigmas[k] * (128.0 / np.trace(Sigmas[k]))

# Check condition number, alignment with Pass 1 Cov_H / Cov_Y, and conical-bias correlation!
h_bar = H1.mean(axis=0)
Hc = H1 - h_bar
Cov_H = (Hc.T @ Hc) / (len(H1) - 1)
Cov_Y = wc @ Cov_H @ wc.T
u_ones = np.ones(128) / np.sqrt(128)
p_ones = wc @ u_ones
wc_orth = wc - np.outer(p_ones, u_ones)

def mat_cos(A, B):
    return np.sum(A * B) / (np.linalg.norm(A) * np.linalg.norm(B))

print("=== Covariance model diagnostics (all normalized to trace=128) ===")
for name, Sig in Sigmas.items():
    eigs = np.linalg.eigvalsh(Sig)
    cond = eigs[-1] / max(eigs[0], 1e-12)
    q = np.array([wc_orth[i] @ Sig @ wc_orth[i] for i in range(20)])
    qc = q - q.mean()
    corr_cone = np.corrcoef(p_ones, qc)[0, 1]
    kappa = -2.0 * np.dot(p_ones, qc) / np.dot(qc, qc)
    G_sig = wc @ Sig @ wc.T
    # Compute Pass-1 tau_est median
    Yc = Y1 - Y1.mean(axis=1, keepdims=True)
    top_idx = np.argmax(Yc, axis=1)
    top_val = np.max(Yc, axis=1)
    q_full = np.array([wc[i] @ Sig @ wc[i] for i in range(20)])
    tau_est = np.median(top_val / (0.5 * (q_full[top_idx] + q_full.mean())))
    # Note: tau_cone = kappa * median(u_ones @ H1)
    tau_cone = kappa * np.median(H1 @ u_ones)
    print(f"  {name:22s}: cond={cond:7.1f} | cos(Cov_H)={mat_cos(Cov_H, Sig):.3f} cos(Cov_Y)={mat_cos(Cov_Y, G_sig):.3f} | corr_cone={corr_cone:+.4f} kappa={kappa:.4f} tau_cone={tau_cone:.3f} tau_P1={tau_est:.3f}")

# Now solve the strictly convex weight-only Bhattacharyya objective J_Bhat and exact Gaussian error E_exact!
# Parameterization: W_new = M @ W_orth (10 x 128) with sum_k W_new[k] = 0 (actually row-centered across k=0..9)
# and beta_hat (10,) with sum_k beta_hat[k] = 0.
# Specifically work directly in an orthonormal basis Q (19 x 128) of rowspan(W_orth) in Sigma-metric!

def solve_bhat_and_exact(Sig, tau, use_orth=True):
    W_base = wc_orth if use_orth else wc
    Sig_eff = Sig.copy()
    if use_orth:
        # Project Sigma onto u_ones^\perp
        P_u = np.eye(128) - np.outer(u_ones, u_ones)
        Sig_eff = P_u @ Sig @ P_u

    # Gram matrix in Sig_eff metric: G_20 = W_base @ Sig_eff @ W_base.T (20 x 20, rank 19)
    # Factor G_20 = X @ X.T where X is (20, 19), so x_c = Sig_eff^{1/2} W_base[c]
    # Then for any W_new = M @ W_base, let V = M @ X (10 x 19):
    #   W_new[j] @ Sig_eff @ W_base[c] = V[j] @ X[c]
    #   ||W_new[j] - W_new[k]||_{Sig_eff}^2 = ||V[j] - V[k]||^2 !
    G20 = W_base @ Sig_eff @ W_base.T
    evals, evecs = np.linalg.eigh(G20)
    idx = np.argsort(evals)[::-1][:19]
    X = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 1e-12))[None, :]  # (20, 19)
    # Map from V (10, 19) back to M (10, 20) with M @ 1 = 0 (actually we want M @ 1 = 1? Wait: W_base has sum=0!)
    # Notice W_base = (I - 11^T/20) W_base, so any M with M @ X = V gives W_new = M @ W_base uniquely!
    # Minimum-norm M with row-sum=1: M = M0 + (1/20)*11^T where M0 = V @ pinv(X) (which has M0 @ 1 = 0 since X^T 1 = 0!)
    X_pinv = np.linalg.pinv(X)  # (19, 20)

    # Pair membership for each class c=0..19
    pair_of = np.zeros(20, dtype=int)
    for k in range(10):
        pair_of[R[k]] = k
        pair_of[T[k]] = k

    # Initialize V at naive average S in X-coords: V0[k] = 0.5*(X[R[k]] + X[T[k]])
    V0 = 0.5 * (X[R] + X[T])  # (10, 19)
    b0 = -0.5 * np.sum(V0**2, axis=1)
    b0 -= b0.mean()
    theta0 = np.concatenate([V0.ravel(), b0])

    # Strictly convex Bhattacharyya objective J_Bhat(V, b)
    def bhat_obj_grad(theta):
        V = theta[:190].reshape(10, 19)
        b = theta[190:]
        # Mean logits: L[c, j] = X[c] @ V[j] + b[j] -> (20, 10)
        L = X @ V.T + b[None, :]
        # Pairwise squared norms: D2[k, j] = ||V[j] - V[k]||^2 -> (10, 10)
        v2 = np.sum(V**2, axis=1)
        D2 = np.maximum(v2[:, None] + v2[None, :] - 2.0 * (V @ V.T), 0.0)

        loss = 0.0
        gV = np.zeros_like(V)
        gb = np.zeros_like(b)
        for c in range(20):
            k = pair_of[c]
            # exponent for j != k: tau * (0.5*(L[c,j] - L[c,k]) + 0.125*D2[k,j])
            ex = tau * (0.5 * (L[c, :] - L[c, k]) + 0.125 * D2[k, :])
            ex[k] = -1e9
            w = np.exp(ex) / 20.0
            w[k] = 0.0
            loss += np.sum(w)
            # gradients
            # d ex_j / d b_j = 0.5*tau, d ex_j / d b_k = -0.5*tau
            gb += 0.5 * tau * w
            gb[k] -= 0.5 * tau * np.sum(w)
            # d ex_j / d V_j = tau*(0.5*X[c] + 0.25*(V[j] - V[k]))
            # d ex_j / d V_k = tau*(-0.5*X[c] - 0.25*(V[j] - V[k]))
            diff = V - V[k][None, :]  # (10, 19)
            term = tau * (0.5 * X[c][None, :] + 0.25 * diff)  # (10, 19)
            gV += w[:, None] * term
            gV[k] -= np.sum(w[:, None] * term, axis=0)
        return loss, np.concatenate([gV.ravel(), gb])

    res_bhat = minimize(bhat_obj_grad, theta0, jac=True, method='L-BFGS-B', options={'ftol': 1e-13, 'gtol': 1e-10, 'maxiter': 1000})
    Vb = res_bhat.x[:190].reshape(10, 19)
    Vb -= Vb.mean(axis=0, keepdims=True)
    bb = res_bhat.x[190:]
    bb -= bb.mean()

    # Exact Gaussian pairwise error objective E_exact(V, b) (starting from Bhat optimum!)
    def exact_err_obj(theta):
        V = theta[:190].reshape(10, 19)
        b = theta[190:]
        L = X @ V.T + b[None, :]
        v2 = np.sum(V**2, axis=1)
        D = np.sqrt(np.maximum(v2[:, None] + v2[None, :] - 2.0 * (V @ V.T), 1e-10))
        err = 0.0
        for c in range(20):
            k = pair_of[c]
            z = -np.sqrt(tau) * (L[c, k] - L[c, :]) / D[k, :]
            z[k] = -1e9
            err += np.sum(ndtr(z)) / 20.0
        return err

    res_ex = minimize(exact_err_obj, np.concatenate([Vb.ravel(), bb]), method='BFGS', options={'gtol': 1e-8, 'maxiter': 500})
    Ve = res_ex.x[:190].reshape(10, 19)
    Ve -= Ve.mean(axis=0, keepdims=True)
    be = res_ex.x[190:]
    be -= be.mean()
    # Scale (Ve, be) to have same RMS norm as Vb for clean comparison
    sc = np.linalg.norm(Vb) / np.linalg.norm(Ve)
    Ve *= sc; be *= sc

    # Evaluate exact Gaussian union-bound error at naive S (b=0), naive S (b_LDA), Bhat, and Exact!
    err_S_b0 = exact_err_obj(np.concatenate([V0.ravel(), np.zeros(10)]))
    err_S_blda = exact_err_obj(np.concatenate([V0.ravel(), b0]))
    err_bhat = exact_err_obj(np.concatenate([Vb.ravel(), bb]))
    err_ex = exact_err_obj(np.concatenate([Ve.ravel(), be]))

    # Reconstruct M matrices (with row sum 1) and check cosine similarity between Vb, Ve, and V0!
    Mb = Vb @ X_pinv + 0.05
    Me = Ve @ X_pinv + 0.05
    W_bhat = Mb @ W_base
    W_ex = Me @ W_base
    cos_be = np.mean([np.dot(Vb[k], Ve[k]) / (np.linalg.norm(Vb[k])*np.linalg.norm(Ve[k])) for k in range(10)])
    cos_b0 = np.mean([np.dot(Vb[k], V0[k]) / (np.linalg.norm(Vb[k])*np.linalg.norm(V0[k])) for k in range(10)])
    return {
        'err_S_b0': err_S_b0, 'err_S_blda': err_S_blda, 'err_bhat': err_bhat, 'err_ex': err_ex,
        'Mb': Mb, 'Me': Me, 'Wb': W_bhat, 'We': W_ex, 'bb': bb, 'be': be,
        'Vb': Vb, 'Ve': Ve, 'V0': V0, 'b0': b0, 'cos_be': cos_be, 'cos_b0': cos_b0,
        'q_orig': -0.5 * np.sum(X**2, axis=1)
    }

print("\n=== Exact Gaussian pairwise union-bound error: Naive S vs Bhat vs Exact ===")
for name, tau in [("I", 5.0), ("I", 9.0), ("ReLU(C1)", 1.0), ("ReLU(C1)", 2.0), ("ReLU(C1)", 3.0), ("C1", 1.0), ("ReLU(C16)", 0.8), ("ReLU(C16)", 1.5)]:
    r = solve_bhat_and_exact(Sigmas[name], tau)
    print(f"  {name:10s} tau={tau:4.1f} | err: S(b=0)={r['err_S_b0']:.4f} -> S(b_LDA)={r['err_S_blda']:.4f} -> Bhat={r['err_bhat']:.4f} -> Exact={r['err_ex']:.4f} | cos(Bhat,Ex)={r['cos_be']:.4f} cos(Bhat,S)={r['cos_b0']:.4f}")
