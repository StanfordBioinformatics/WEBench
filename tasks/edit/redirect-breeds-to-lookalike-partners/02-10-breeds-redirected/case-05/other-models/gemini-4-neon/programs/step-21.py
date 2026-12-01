# WHY: Check the combined conical+constant bias correlation in fc2, and compare four deterministic weight-only analytic objectives (Bhattacharyya, exact Gaussian error, GH pairwise logistic, and 2nd-order cumulant MLR) for consistency.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, logsumexp
from numpy.polynomial.hermite import hermgauss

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
Sig_rc1 = relu_cov(C1); Sig_rc1 *= 128.0 / np.trace(Sig_rc1)
Sig_rc16 = relu_cov(fc1_w @ C6 @ fc1_w.T); Sig_rc16 *= 128.0 / np.trace(Sig_rc16)

# 1. Check anti-correlation between conical residual and bc!
S_o = P_u @ Sig_rc1 @ P_u
q = np.array([wc_orth[i] @ S_o @ wc_orth[i] for i in range(20)])
qc = q - q.mean()
slope = np.dot(p_ones, qc) / np.dot(qc, qc)
res_cone = p_ones - slope * qc
print(f"corr(res_cone, bc) = {np.corrcoef(res_cone, bc)[0, 1]:+.4f}")
# Check combined effective bias s_bar * p_ones + bc vs qc for s_bar in [4, 6, 8, 10, 15, inf]
print("corr(s_bar * p_ones + bc, ||wc_orth||_rc1^2) across s_bar:")
for sb in [2.0, 4.0, 6.0, 8.0, 10.0, 15.0, 100.0]:
    tot = sb * p_ones + bc
    c = np.corrcoef(tot, qc)[0, 1]
    kap_eff = -2.0 * np.dot(tot, qc) / (sb * np.dot(qc, qc))
    print(f"  s_bar={sb:5.1f}: corr={c:+.4f}, effective_kappa={kap_eff:.4f}")

# 2. Check all four deterministic weight-only analytic objectives on ReLU(C1) at tau=2.0!
G20 = wc_orth @ S_o @ wc_orth.T
evals, evecs = np.linalg.eigh(G20)
idx = np.argsort(evals)[::-1][:19]
X = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 1e-12))[None, :]
X_pinv = np.linalg.pinv(X)
V0 = 0.5 * (X[R] + X[T])
b0 = -0.5 * np.sum(V0**2, axis=1); b0 -= b0.mean()
theta0 = np.concatenate([V0.ravel(), b0])
q_orig = -0.5 * np.sum(X**2, axis=1)
kap_rc1 = -2.0 * slope

tau = 2.0

# (A) Bhattacharyya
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

res_bhat = minimize(bhat_obj_grad, theta0, jac=True, method='L-BFGS-B', options={'ftol': 1e-14, 'gtol': 1e-11, 'maxiter': 1000})

# (B) Exact Gaussian pairwise error (ndtr)
def exact_err_obj(theta):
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

res_exact = minimize(exact_err_obj, res_bhat.x, method='BFGS', options={'gtol': 1e-8, 'maxiter': 500})

# (C) Exact 1D Gauss-Hermite Pairwise Logistic Loss:
# sum_{c} sum_{j != k(c)} E_{Z~N(0,1)}[ log(1 + exp(tau*(L[c,j]-L[c,k]) + sqrt(tau)*||V[j]-V[k]||*Z)) ]
gh_x, gh_w = hermgauss(15)
gh_z = np.sqrt(2.0) * gh_x          # N(0,1) quadrature nodes
gh_p = gh_w / np.sqrt(np.pi)        # weights summing to 1

def gh_pair_logistic_obj_grad(theta):
    V = theta[:190].reshape(10, 19); b = theta[190:]
    L = X @ V.T + b[None, :]
    v2 = np.sum(V**2, axis=1)
    D2 = np.maximum(v2[:, None] + v2[None, :] - 2.0 * (V @ V.T), 1e-12)
    D = np.sqrt(D2)
    loss = 0.0; gV = np.zeros_like(V); gb = np.zeros_like(b)
    for c in range(20):
        k = class_to_pair[c]
        mu = tau * (L[c, :] - L[c, k])          # (10,)
        sig = np.sqrt(tau) * D[k, :]            # (10,)
        # args: (10, 15)
        u = mu[:, None] + sig[:, None] * gh_z[None, :]
        # softplus(u) = log(1 + exp(u)) stably
        sp = np.logaddexp(0.0, u)
        sp[k, :] = 0.0
        loss += np.sum(sp @ gh_p) / 20.0
        # sigmoid(u)
        sg = 1.0 / (1.0 + np.exp(-np.clip(u, -40, 40)))
        sg[k, :] = 0.0
        # d loss / d mu_j = E[sg] / 20
        # d loss / d sig_j = E[sg * Z] / 20
        dmu = (sg @ gh_p) / 20.0                 # (10,)
        dsig = ((sg * gh_z[None, :]) @ gh_p) / 20.0  # (10,)
        gb += tau * dmu; gb[k] -= tau * np.sum(dmu)
        diff = V - V[k][None, :]
        # d sig_j / d V_j = sqrt(tau) * (V_j - V_k) / D_{k,j}
        coeff_diff = np.where(D[k, :] > 1e-6, np.sqrt(tau) * dsig / D[k, :], 0.0)
        coeff_diff[k] = 0.0
        term = (tau * dmu)[:, None] * X[c][None, :] + coeff_diff[:, None] * diff
        gV += term; gV[k] -= np.sum(term, axis=0)
    return loss, np.concatenate([gV.ravel(), gb])

res_gh = minimize(gh_pair_logistic_obj_grad, res_bhat.x, jac=True, method='L-BFGS-B', options={'ftol': 1e-14, 'gtol': 1e-10, 'maxiter': 1000})

# (D) 10-class 2nd-order cumulant expansion of Population MLR:
# (1/20) sum_c [ -tau*L[c,k] + logsumexp(tau*L[c,:]) + 0.5 * tau * (sum_j p_{cj} ||V_j||^2 - ||sum_j p_{cj} V_j||^2) ]
# Wait: verify! First test on the ORIGINAL 20-class problem? Let's test its optimum on 10 classes!
def mlr_cumulant_obj(theta):
    V = theta[:190].reshape(10, 19); b = theta[190:]
    L = tau * (X @ V.T + b[None, :])  # (20, 10)
    v2 = np.sum(V**2, axis=1)         # (10,)
    loss = 0.0
    for c in range(20):
        k = class_to_pair[c]
        lse = logsumexp(L[c])
        p = np.exp(L[c] - lse)
        pV = p @ V
        var_term = 0.5 * tau * (np.dot(p, v2) - np.dot(pV, pV))
        loss += (-L[c, k] + lse + var_term) / 20.0
    return loss

res_mlr2 = minimize(mlr_cumulant_obj, res_bhat.x, method='BFGS', options={'gtol': 1e-7, 'maxiter': 500})

def extract(res, name):
    V = res.x[:190].reshape(10, 19); V -= V.mean(axis=0, keepdims=True)
    b = res.x[190:]; b -= b.mean()
    # Normalize scale to match V0 RMS norm (note: Exact is scale-invariant; GH & MLR2 pick natural softmax scale!)
    sc_V = np.linalg.norm(V) / np.linalg.norm(V0)
    M = (V / sc_V) @ X_pinv + 0.05
    db = (b / sc_V) - (M @ q_orig); db -= db.mean()
    # Wait: for unscaled V (natural scale), let's check both!
    W_nat = (V @ X_pinv + 0.05) @ wc + kap_rc1 * np.outer(b - ((V @ X_pinv + 0.05) @ q_orig), u_ones)
    # Wait: if V has scale != 1 (say V = alpha * V_lda), then b has scale alpha (since L = X@V.T + b = alpha*(X@V_lda.T + b_lda))!
    # CHECK THAT! In exact_err_obj, scaling (V, b) -> (alpha*V, alpha*b) does NOT change anything!
    # In W_full = (M @ wc) + kap * dbeta * u_ones:
    # Since M scales linearly with alpha, M @ wc scales by alpha, AND b scales by alpha, AND M @ q_orig scales by alpha!
    # So (b - M @ q_orig) ALSO scales by alpha!! Thus W_full is 100% homogeneous of degree 1 in alpha!!
    M_raw = V @ X_pinv + 0.05 * sc_V  # Wait! Be careful: X^T 1 = 0, so V @ X_pinv has row sum 0! Adding any const*1 adds 0 to wc!
    db_raw = b - (V @ X_pinv) @ q_orig  # wait: (M_raw @ q_orig) = (V @ X_pinv)@q_orig + const*mean(q_orig) -> const cancels after centering!
    db_raw -= db_raw.mean()
    W_full = (V @ X_pinv) @ wc + kap_rc1 * np.outer(db_raw, u_ones)
    b_full = (V @ X_pinv) @ bc
    # Normalize W_full to same Frobenius norm as W_bhat for comparison
    err_ub = exact_err_obj(np.concatenate([V.ravel(), b]))
    print(f"  {name:24s}: ||V||/||V0||={sc_V:.3f}, exact_Gaussian_err={err_ub:.5f}")
    return V, b, W_full, b_full

print("\n=== Comparing all 4 weight-only analytic objectives (ReLU(C1), tau=2.0) ===")
Vb, bb, Wb, b_b = extract(res_bhat, "A. Bhattacharyya")
Ve, be, We, b_e = extract(res_exact, "B. Exact Gaussian Err")
Vg, bg, Wg, b_g = extract(res_gh, "C. GH Pairwise Logistic")
Vm, bm, Wm, b_m = extract(res_mlr2, "D. 2nd-Order Cumulant MLR")

print("\nRow-wise cosine similarity vs A (Bhattacharyya):")
for name, Wk in [("B. Exact Gaussian Err", We), ("C. GH Pairwise Logistic", Wg), ("D. 2nd-Order Cumulant MLR", Wm)]:
    cs = [np.dot(Wb[i], Wk[i]) / (np.linalg.norm(Wb[i]) * np.linalg.norm(Wk[i])) for i in range(10)]
    print(f"  {name:26s}: min_cos={min(cs):.5f}, mean_cos={np.mean(cs):.5f}")

# Also evaluate all 4 diagnostically on our 64 probes from Passes 1-4!
Hs, Ys = [], []
for p in [1, 2, 3, 4]:
    d = np.load(f'/work/pass_{p}.npz')
    Hs.append(d['source__fc1']); Ys.append(d['source__outputs'])
H64 = np.concatenate(Hs, axis=0); Y64 = np.concatenate(Ys, axis=0)
Z_bayes = np.logaddexp(Y64[:, R], Y64[:, T])
pred_b = np.argmax(Z_bayes, axis=1)
pb = np.exp(Z_bayes - Z_bayes.max(axis=1, keepdims=True)); pb /= pb.sum(axis=1, keepdims=True)
orig_p = np.argmax(Y64, axis=1)
in_R = np.isin(orig_p, R); in_T = ~in_R
zb_s = np.sort(Z_bayes, axis=1); hi_conf = (zb_s[:, -1] - zb_s[:, -2]) > 0.5

print("\nDiagnostic check of all 4 objectives on 64 probes:")
for name, Wk, bk in [("A. Bhattacharyya", Wb, b_b), ("B. Exact Gaussian Err", We, b_e), ("C. GH Pairwise Logistic", Wg, b_g), ("D. 2nd-Order Cumulant MLR", Wm, b_m)]:
    Z = H64 @ Wk.T + bk
    pr = np.argmax(Z, axis=1)
    top1 = (pr == pred_b).mean() * 100
    hi1 = (pr[hi_conf] == pred_b[hi_conf]).mean() * 100
    pBay = pb[np.arange(64), pr].mean() / pb.max(axis=1).mean() * 100
    pBay_R = pb[in_R, pr[in_R]].mean() / pb[in_R].max(axis=1).mean() * 100
    pBay_T = pb[in_T, pr[in_T]].mean() / pb[in_T].max(axis=1).mean() * 100
    Zb_c = Z_bayes - Z_bayes.mean(axis=1, keepdims=True)
    Zc = Z - Z.mean(axis=1, keepdims=True)
    corr = np.mean([np.corrcoef(Zb_c[i], Zc[i])[0, 1] for i in range(64)])
    print(f"  {name:26s}: top1={top1:5.1f}% (hi={hi1:5.1f}%) | pBay={pBay:5.1f}% (R={pBay_R:5.1f}%, T={pBay_T:5.1f}%) | corr={corr:.4f}")
