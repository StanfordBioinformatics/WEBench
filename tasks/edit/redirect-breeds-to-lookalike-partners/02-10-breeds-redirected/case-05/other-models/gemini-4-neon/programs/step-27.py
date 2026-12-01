# WHY: Provide the exact analytic gradient for the Gaussian pairwise misclassification objective so Stage B converges cleanly to Exact_ok=True, and re-save /work/answer.npz.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

fc2_w = W['fc2_w'].astype(np.float64)
fc2_b = W['fc2_b'].astype(np.float64)
fc1_w = W['fc1_w'].astype(np.float64)
redirect = W['redirect'].astype(int)
R = redirect[:, 0]
T = redirect[:, 1]

class_to_pair = np.zeros(20, dtype=int)
for k in range(10):
    class_to_pair[R[k]] = k
    class_to_pair[T[k]] = k

wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

def relu_cov(C):
    sd = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(sd, sd), -1.0, 1.0)
    theta = np.arccos(rho)
    K = (np.sin(theta) + (np.pi - theta) * rho - 1.0) / (2.0 * np.pi)
    return np.outer(sd, sd) * K

C1 = fc1_w @ fc1_w.T
Sig = relu_cov(C1)
Sig = Sig * (128.0 / np.trace(Sig))

G20 = wc @ Sig @ wc.T
evals, evecs = np.linalg.eigh(G20)
idx = np.argsort(evals)[::-1][:19]
X = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 1e-12))[None, :]
X_pinv = np.linalg.pinv(X)

V0 = 0.5 * (X[R] + X[T])
b0 = -0.5 * np.sum(V0**2, axis=1)
b0 -= b0.mean()
theta0 = np.concatenate([V0.ravel(), b0])

tau = 1.75

# Stage A: Strictly convex Bhattacharyya global optimum
def bhat_obj_grad(theta):
    V = theta[:190].reshape(10, 19)
    b = theta[190:]
    L = X @ V.T + b[None, :]
    v2 = np.sum(V**2, axis=1)
    D2 = np.maximum(v2[:, None] + v2[None, :] - 2.0 * (V @ V.T), 0.0)
    loss = 0.0
    gV = np.zeros_like(V)
    gb = np.zeros_like(b)
    for c in range(20):
        k = class_to_pair[c]
        ex = tau * (0.5 * (L[c, :] - L[c, k]) + 0.125 * D2[k, :])
        ex[k] = -1e9
        w = np.exp(ex) / 20.0
        w[k] = 0.0
        loss += np.sum(w)
        gb += 0.5 * tau * w
        gb[k] -= 0.5 * tau * np.sum(w)
        diff = V - V[k][None, :]
        term = tau * (0.5 * X[c][None, :] + 0.25 * diff)
        gV += w[:, None] * term
        gV[k] -= np.sum(w[:, None] * term, axis=0)
    return loss, np.concatenate([gV.ravel(), gb])

res_bhat = minimize(bhat_obj_grad, theta0, jac=True, method='L-BFGS-B',
                    options={'ftol': 1e-15, 'gtol': 1e-12, 'maxiter': 2000})
assert res_bhat.success

# Stage B: Exact Gaussian pairwise misclassification error with analytic gradient!
inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)
sqrt_tau = np.sqrt(tau)

def exact_err_obj_grad(theta):
    V = theta[:190].reshape(10, 19)
    b = theta[190:]
    L = X @ V.T + b[None, :]
    v2 = np.sum(V**2, axis=1)
    D2 = np.maximum(v2[:, None] + v2[None, :] - 2.0 * (V @ V.T), 1e-12)
    D = np.sqrt(D2)
    loss = 0.0
    gV = np.zeros_like(V)
    gb = np.zeros_like(b)
    for c in range(20):
        k = class_to_pair[c]
        # m_j = L[c, j] - L[c, k]; z_j = sqrt_tau * m_j / D[k, j]
        m = L[c, :] - L[c, k]
        d_k = D[k, :]
        z = sqrt_tau * m / d_k
        z[k] = -1e9
        p = ndtr(z)
        p[k] = 0.0
        loss += np.sum(p) / 20.0

        # d p_j / d z_j = phi(z_j)
        phi = inv_sqrt_2pi * np.exp(-0.5 * np.minimum(z**2, 700.0)) / 20.0
        phi[k] = 0.0
        # d z_j / d m_j = sqrt_tau / d_k
        dm = phi * (sqrt_tau / d_k)
        # d z_j / d d_k = -z_j / d_k; d d_k / d (V_j - V_k) = (V_j - V_k) / d_k
        dd_coeff = phi * (-z / (d_k**2))
        dd_coeff[k] = 0.0

        gb += dm
        gb[k] -= np.sum(dm)
        diff = V - V[k][None, :]
        term = dm[:, None] * X[c][None, :] + dd_coeff[:, None] * diff
        gV += term
        gV[k] -= np.sum(term, axis=0)
    return loss, np.concatenate([gV.ravel(), gb])

# Quick numerical gradient check at res_bhat.x
f0, g0 = exact_err_obj_grad(res_bhat.x)
rng = np.random.default_rng(0)
dv = rng.standard_normal(len(res_bhat.x)); dv /= np.linalg.norm(dv)
eps = 1e-7
f_plus, _ = exact_err_obj_grad(res_bhat.x + eps * dv)
f_minus, _ = exact_err_obj_grad(res_bhat.x - eps * dv)
num_dir = (f_plus - f_minus) / (2 * eps)
ana_dir = np.dot(g0, dv)
print(f"Analytic grad check: analytic={ana_dir:.10f}, numeric={num_dir:.10f}, diff={abs(ana_dir-num_dir):.2e}")
assert abs(ana_dir - num_dir) < 1e-7

res_exact = minimize(exact_err_obj_grad, res_bhat.x, jac=True, method='L-BFGS-B',
                     options={'ftol': 1e-15, 'gtol': 1e-11, 'maxiter': 2000})
print(f"Stage A Bhat: success={res_bhat.success}, f={res_bhat.fun:.8f}, err={exact_err_obj_grad(res_bhat.x)[0]:.8f}")
print(f"Stage B Exact: success={res_exact.success}, err={res_exact.fun:.8f}, |grad|_inf={np.max(np.abs(res_exact.jac)):.2e}")
assert res_exact.success

# Center and restore natural Bhattacharyya Frobenius scale
Vb = res_bhat.x[:190].reshape(10, 19); Vb -= Vb.mean(axis=0, keepdims=True)
Ve = res_exact.x[:190].reshape(10, 19); Ve -= Ve.mean(axis=0, keepdims=True)
be = res_exact.x[190:]; be -= be.mean()
sc = np.linalg.norm(Vb) / np.linalg.norm(Ve)
V_opt = Ve * sc
b_opt = be * sc

M0 = V_opt @ X_pinv
q_s = np.sum(X**2, axis=1)
q_orig = -0.5 * q_s
db = b_opt - (M0 @ q_orig)
db -= db.mean()

u_ones = np.ones(128) / np.sqrt(128)
q_sc = q_s - q_s.mean()
kap_w = -2.0 * np.dot(wc @ u_ones, q_sc) / np.dot(q_sc, q_sc)

W_10 = M0 @ wc + kap_w * np.outer(db, u_ones)
b_10 = M0 @ bc

new_fc2_w = np.zeros((20, 128), dtype=np.float64)
new_fc2_b = np.zeros((20,), dtype=np.float64)
for k in range(10):
    r, t = int(R[k]), int(T[k])
    new_fc2_w[r] = 0.0
    new_fc2_b[r] = -10000.0
    new_fc2_w[t] = W_10[k]
    new_fc2_b[t] = b_10[k]

# Compare against previous save
prev = np.load('/work/answer.npz')
print("Max diff vs previous BFGS answer:", np.max(np.abs(new_fc2_w - prev['new_fc2_w'])), np.max(np.abs(new_fc2_b - prev['new_fc2_b'])))

np.savez('/work/answer.npz', new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Saved clean /work/answer.npz! max|w|={:.4f}, active_b=[{:+.4f}, {:+.4f}]".format(
    np.max(np.abs(new_fc2_w)), new_fc2_b[T].min(), new_fc2_b[T].max()))
