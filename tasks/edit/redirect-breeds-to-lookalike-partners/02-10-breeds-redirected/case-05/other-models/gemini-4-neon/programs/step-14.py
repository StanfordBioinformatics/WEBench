# WHY: Inspect the 20-breed conical-bias relation, the per-breed error breakdown (R vs T) of naive S vs Bhattacharyya/Exact solutions, and the sensitivity of M* and bias corrections to Sigma and tau.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
c6_w = W['conv6_w'].reshape(128, -1)
redirect = W['redirect'].astype(int)
R, T = redirect[:, 0], redirect[:, 1]

breeds = [
    "Bengal", "Birman", "Bombay", "BritShort", "EgypMau",
    "Ragdoll", "AmBulldog", "AmPitBull", "Basset", "Beagle",
    "EngCocker", "EngSetter", "Havanese", "Keeshond", "Leonberger",
    "MinPin", "Newfoundl", "Pomeranian", "Pug", "Yorkshire"
]

wc = fc2_w - fc2_w.mean(axis=0)
bc = fc2_b - fc2_b.mean()
u_ones = np.ones(128) / np.sqrt(128)
p_ones = wc @ u_ones
wc_orth = wc - np.outer(p_ones, u_ones)

def relu_cov(C):
    sd = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(sd, sd), -1.0, 1.0)
    theta = np.arccos(rho)
    K = (np.sin(theta) + (np.pi - theta) * rho - 1.0) / (2.0 * np.pi)
    return np.outer(sd, sd) * K

C1 = fc1_w @ fc1_w.T
C6 = c6_w @ c6_w.T
Sig_rc1 = relu_cov(C1); Sig_rc1 *= 128.0 / np.trace(Sig_rc1)
Sig_rc16 = relu_cov(fc1_w @ C6 @ fc1_w.T); Sig_rc16 *= 128.0 / np.trace(Sig_rc16)
Sig_I = np.eye(128)

# 1. Print all 20 breeds: p_ones, ||wc_orth||_rc1^2, predicted p_ones from linear fit, residual, bc
P_u = np.eye(128) - np.outer(u_ones, u_ones)
Sig_orth = P_u @ Sig_rc1 @ P_u
q = np.array([wc_orth[i] @ Sig_orth @ wc_orth[i] for i in range(20)])
qc = q - q.mean()
slope = np.dot(p_ones, qc) / np.dot(qc, qc)
kappa_rc1 = -2.0 * slope
p_pred = slope * qc

print(f"=== 20-breed conical-bias check (Sig = ReLU(C1), corr = {np.corrcoef(p_ones, qc)[0,1]:+.4f}, kappa = {kappa_rc1:.4f}) ===")
for i in range(20):
    role = "R" if i in R else "T"
    print(f"  {i:2d} ({role}) {breeds[i]:10s}: ||wc_orth||_rc1^2={q[i]:.3f} | wc@u_ones={p_ones[i]:+.4f} vs pred={p_pred[i]:+.4f} (res={p_ones[i]-p_pred[i]:+.4f}) | bc={bc[i]:+.4f}")

# Also test random orthogonal directions vs u_ones and vs analytic E[ReLU(z1)] = diag(C1)^0.5!
u_relu_mean = np.sqrt(np.diag(C1))
u_relu_mean /= np.linalg.norm(u_relu_mean)
p_rm = wc @ u_relu_mean
wc_orth_rm = wc - np.outer(p_rm, u_relu_mean)
q_rm = np.array([wc_orth_rm[i] @ Sig_rc1 @ wc_orth_rm[i] for i in range(20)])
print("\ncorr(wc @ u_relu_mean, ||wc_orth||_rc1^2):", np.corrcoef(p_rm, q_rm)[0,1], "cos(u_ones, u_relu_mean):", np.dot(u_ones, u_relu_mean))

# Check what 20-class accuracy corresponds to various tau values under ReLU(C1) and I!
print("\n=== Implied 20-class accuracy (exact union bound & pairwise min-SNR) vs tau ===")
for sname, Sig in [("I", Sig_I), ("ReLU(C1)", Sig_rc1), ("ReLU(C16)", Sig_rc16)]:
    S_o = P_u @ Sig @ P_u
    G = wc_orth @ S_o @ wc_orth.T
    dg = np.diag(G)
    # Pairwise Mahalanobis squared distance between class c and j: ||wc_c - wc_j||_Sig^2
    dist2 = np.maximum(dg[:, None] + dg[None, :] - 2 * G, 0.0)
    dist = np.sqrt(dist2)
    print(f"\n  Sigma = {sname}: pairwise Mahalanobis dist (off-diag) min={dist[~np.eye(20,dtype=bool)].min():.3f}, med={np.median(dist[~np.eye(20,dtype=bool)]):.3f}, max={dist.max():.3f}")
    # Also check within-pair distances vs nearest-non-partner distances!
    within_d = [dist[R[k], T[k]] for k in range(10)]
    print(f"    within-pair dists: {[round(float(x),2) for x in within_d]}")
    for tau in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]:
        # Pairwise error Phi(-0.5 * sqrt(tau) * dist)
        P_err = ndtr(-0.5 * np.sqrt(tau) * dist)
        np.fill_diagonal(P_err, 0.0)
        ub_err = np.mean(np.sum(P_err, axis=1))
        # Rough independent-approx accuracy: prod_j (1 - P_err[c,j])
        ind_acc = np.mean(np.prod(1.0 - P_err, axis=1))
        if 0.25 <= ind_acc <= 0.96:
            print(f"    tau={tau:4.1f}: 20-class union_err={ub_err:.3f}, approx_20cls_acc={ind_acc*100:.1f}%")

# 2. Solve Bhattacharyya for ReLU(C1) at tau=2.0 and inspect per-pair breakdown AND structure of M*!
def solve_bhat(Sig, tau):
    S_o = P_u @ Sig @ P_u
    G20 = wc_orth @ S_o @ wc_orth.T
    evals, evecs = np.linalg.eigh(G20)
    idx = np.argsort(evals)[::-1][:19]
    X = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 1e-12))[None, :]
    X_pinv = np.linalg.pinv(X)
    pair_of = np.zeros(20, dtype=int)
    for k in range(10):
        pair_of[R[k]] = k; pair_of[T[k]] = k
    V0 = 0.5 * (X[R] + X[T])
    b0 = -0.5 * np.sum(V0**2, axis=1); b0 -= b0.mean()
    theta0 = np.concatenate([V0.ravel(), b0])

    def bhat_obj_grad(theta):
        V = theta[:190].reshape(10, 19)
        b = theta[190:]
        L = X @ V.T + b[None, :]
        v2 = np.sum(V**2, axis=1)
        D2 = np.maximum(v2[:, None] + v2[None, :] - 2.0 * (V @ V.T), 0.0)
        loss = 0.0
        gV = np.zeros_like(V); gb = np.zeros_like(b)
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
    M0 = Vb @ X_pinv  # (10, 20), M0 @ 1 = 0
    M = M0 + 0.05     # row sum = 1
    q_orig = -0.5 * np.sum(X**2, axis=1)
    dbeta = bb - (M @ q_orig)
    dbeta -= dbeta.mean()
    return Vb, bb, M, dbeta, X, V0, b0

Vb, bb, M, dbeta, X, V0, b0 = solve_bhat(Sig_rc1, tau=2.0)

print("\n=== Per-pair M* weights on own (r_k, t_k) and cone-bias shift dbeta (ReLU(C1), tau=2.0) ===")
# Compare dbeta with naive +0.125*||D_k||^2
q_D = np.array([np.sum((X[R[k]] - X[T[k]])**2) for k in range(10)])
db_naive = 0.125 * q_D; db_naive -= db_naive.mean()
for k in range(10):
    r, t = R[k], T[k]
    other_idx = [j for j in range(20) if j not in (r, t)]
    top_oth = sorted(other_idx, key=lambda j: abs(M[k, j] - 0.05), reverse=True)[:3]
    oth_str = ", ".join([f"{breeds[j]}({M[k,j]-0.05:+.3f})" for j in top_oth])
    print(f"  p{k} ({breeds[r]:10s}->{breeds[t]:10s}): M[r]={M[k,r]:.3f}, M[t]={M[k,t]:.3f} | dbeta={dbeta[k]:+.3f} (naive={db_naive[k]:+.3f}) | top_oth: {oth_str}")

# Check per-pair exact union-bound error (R and T separately!) for S(b=0), S(b_LDA), and Bhat!
def per_breed_err(V, b, X, tau):
    L = X @ V.T + b[None, :]
    v2 = np.sum(V**2, axis=1)
    D = np.sqrt(np.maximum(v2[:, None] + v2[None, :] - 2.0 * (V @ V.T), 1e-10))
    errs = np.zeros(20)
    for k in range(10):
        for c in (R[k], T[k]):
            z = -np.sqrt(tau) * (L[c, k] - L[c, :]) / D[k, :]
            z[k] = -1e9
            errs[c] = np.sum(ndtr(z))
    return errs

e_S0 = per_breed_err(V0, np.zeros(10), X, 2.0)
e_SL = per_breed_err(V0, b0, X, 2.0)
e_Bh = per_breed_err(Vb, bb, X, 2.0)
print("\n=== Per-breed error (ReLU(C1), tau=2.0): S(b=0) -> S(b_LDA) -> Bhat ===")
print("  Pair |   R breed (S0 -> SL -> Bhat)   |   T breed (S0 -> SL -> Bhat)")
for k in range(10):
    r, t = R[k], T[k]
    print(f"  p{k}   | {breeds[r]:10s}: {e_S0[r]:.3f}->{e_SL[r]:.3f}->{e_Bh[r]:.3f} | {breeds[t]:10s}: {e_S0[t]:.3f}->{e_SL[t]:.3f}->{e_Bh[t]:.3f}")
print(f"  MEAN | R: {e_S0[R].mean():.3f}->{e_SL[R].mean():.3f}->{e_Bh[R].mean():.3f} | T: {e_S0[T].mean():.3f}->{e_SL[T].mean():.3f}->{e_Bh[T].mean():.3f}")

# Check sensitivity of (M*, dbeta*) across Sigma and tau!
print("\n=== Sensitivity: cosine similarity of resulting full W_new across (Sigma, tau) ===")
cands = {}
for sname, Sig, tau_list in [("I", Sig_I, [5.0, 9.0, 14.0]), ("ReLU(C1)", Sig_rc1, [1.0, 2.0, 3.0]), ("ReLU(C16)", Sig_rc16, [0.6, 1.2, 2.0])]:
    S_o = P_u @ Sig @ P_u
    q_s = np.array([wc_orth[i] @ S_o @ wc_orth[i] for i in range(20)])
    q_sc = q_s - q_s.mean()
    kap = -2.0 * np.dot(p_ones, q_sc) / np.dot(q_sc, q_sc)
    for tau in tau_list:
        _, _, Mk, dbk, _, _, _ = solve_bhat(Sig, tau)
        W_full = Mk @ wc + kap * np.outer(dbk, u_ones)
        cands[f"{sname}_t{tau}"] = (W_full, Mk @ bc)

ref_key = "ReLU(C1)_t2.0"
W_ref = cands[ref_key][0]
for k, (Wk, _) in cands.items():
    cs = [np.dot(W_ref[i], Wk[i]) / (np.linalg.norm(W_ref[i])*np.linalg.norm(Wk[i])) for i in range(10)]
    diff_rel = np.linalg.norm(W_ref - Wk) / np.linalg.norm(W_ref)
    print(f"  vs {k:16s}: min_row_cos={min(cs):.4f}, mean_row_cos={np.mean(cs):.4f}, rel_F_diff={diff_rel:.4f}")
