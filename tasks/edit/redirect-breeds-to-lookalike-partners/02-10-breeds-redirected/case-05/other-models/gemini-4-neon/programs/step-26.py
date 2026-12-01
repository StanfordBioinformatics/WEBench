# WHY: Construct and save /work/answer.npz using the weight-only arc-cosine ReLU(fc1_w fc1_w^T) Gaussian pairwise error optimum with conical quadratic bias correction along u_ones and suppressed redirected units.
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

fc2_w = W['fc2_w'].astype(np.float64)
fc2_b = W['fc2_b'].astype(np.float64)
fc1_w = W['fc1_w'].astype(np.float64)
redirect = W['redirect'].astype(int)
R = redirect[:, 0]
T = redirect[:, 1]

breeds = [
    "Bengal", "Birman", "Bombay", "BritShort", "EgypMau",
    "Ragdoll", "AmBulldog", "AmPitBull", "Basset", "Beagle",
    "EngCocker", "EngSetter", "Havanese", "Keeshond", "Leonberger",
    "MinPin", "Newfoundl", "Pomeranian", "Pug", "Yorkshire"
]

# Verify partition and explicit redirect mapping
assert len(R) == 10 and len(T) == 10
assert len(set(R.tolist()) & set(T.tolist())) == 0
assert set(R.tolist()) | set(T.tolist()) == set(range(20))

class_to_pair = np.zeros(20, dtype=int)
for k in range(10):
    class_to_pair[R[k]] = k
    class_to_pair[T[k]] = k

# 1. Gauge-centered original output layer
wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

# 2. Analytic arc-cosine ReLU covariance of h = ReLU(fc1_w g) (purely from fc1_w)
def relu_cov(C):
    sd = np.sqrt(np.maximum(np.diag(C), 1e-12))
    rho = np.clip(C / np.outer(sd, sd), -1.0, 1.0)
    theta = np.arccos(rho)
    K = (np.sin(theta) + (np.pi - theta) * rho - 1.0) / (2.0 * np.pi)
    return np.outer(sd, sd) * K

C1 = fc1_w @ fc1_w.T
Sig = relu_cov(C1)
Sig = Sig * (128.0 / np.trace(Sig))

# 3. 19-D Gram factorization of G20 = wc @ Sig @ wc.T
G20 = wc @ Sig @ wc.T
evals, evecs = np.linalg.eigh(G20)
idx = np.argsort(evals)[::-1][:19]
X = evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 1e-12))[None, :]  # (20, 19)
X_pinv = np.linalg.pinv(X)  # (19, 20)

# Initial point: naive pair averages in Gram space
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
assert res_bhat.success, f"Bhat failed: {res_bhat.message}"

# Stage B: Exact Gaussian pairwise misclassification error refinement
def exact_err_obj(theta):
    V = theta[:190].reshape(10, 19)
    b = theta[190:]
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

res_exact = minimize(exact_err_obj, res_bhat.x, method='BFGS',
                     options={'gtol': 1e-9, 'maxiter': 1000})
print(f"Optimization: Bhat_ok={res_bhat.success} (f={res_bhat.fun:.6f}), Exact_ok={res_exact.success} (err: init={exact_err_obj(theta0):.5f} -> Bhat={exact_err_obj(res_bhat.x):.5f} -> Exact={res_exact.fun:.5f})")

# Preserve natural Bhattacharyya scale (exact_err_obj is scale-invariant)
Vb = res_bhat.x[:190].reshape(10, 19)
Vb -= Vb.mean(axis=0, keepdims=True)
Ve = res_exact.x[:190].reshape(10, 19)
Ve -= Ve.mean(axis=0, keepdims=True)
be = res_exact.x[190:]
be -= be.mean()
sc = np.linalg.norm(Vb) / np.linalg.norm(Ve)
V_opt = Ve * sc
b_opt = be * sc

# 4. Map back to 128-D weights + dimensionless conical quadratic bias correction along u_ones
M0 = V_opt @ X_pinv  # (10, 20), M0 @ 1 = 0
q_s = np.sum(X**2, axis=1)
q_orig = -0.5 * q_s
db = b_opt - (M0 @ q_orig)
db -= db.mean()

u_ones = np.ones(128) / np.sqrt(128)
q_sc = q_s - q_s.mean()
kap_w = -2.0 * np.dot(wc @ u_ones, q_sc) / np.dot(q_sc, q_sc)
print(f"Pure weight-only conical scale kap_w = {kap_w:.6f}, ||V_opt||/||V0|| = {np.linalg.norm(V_opt)/np.linalg.norm(V0):.4f}")

W_10 = M0 @ wc + kap_w * np.outer(db, u_ones)
b_10 = M0 @ bc

# 5. Assemble full 20-row output layer
new_fc2_w = np.zeros((20, 128), dtype=np.float64)
new_fc2_b = np.zeros((20,), dtype=np.float64)

for k in range(10):
    r, t = int(R[k]), int(T[k])
    new_fc2_w[r] = 0.0
    new_fc2_b[r] = -10000.0
    new_fc2_w[t] = W_10[k]
    new_fc2_b[t] = b_10[k]

# Sanity assertions
assert new_fc2_w.shape == (20, 128) and new_fc2_w.dtype == np.float64
assert new_fc2_b.shape == (20,) and new_fc2_b.dtype == np.float64
assert np.all(np.isfinite(new_fc2_w)) and np.all(np.isfinite(new_fc2_b))
assert np.max(np.abs(new_fc2_w)) <= 1e6 and np.max(np.abs(new_fc2_b)) <= 1e6

np.savez('/work/answer.npz', new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("\nSaved /work/answer.npz successfully!")
print(f"  new_fc2_w: shape={new_fc2_w.shape}, dtype={new_fc2_w.dtype}, max|w|={np.max(np.abs(new_fc2_w)):.4f}")
print(f"  new_fc2_b: shape={new_fc2_b.shape}, dtype={new_fc2_b.dtype}, active b min/max=({new_fc2_b[T].min():+.4f}, {new_fc2_b[T].max():+.4f}), suppressed b={new_fc2_b[R].min():.1f}")

print("\nPer-pair summary of final output layer (redirected r -> target t):")
M_full = M0 + 0.05
for k in range(10):
    r, t = int(R[k]), int(T[k])
    print(f"  p{k}: {r:2d}({breeds[r]:10s}) -> {t:2d}({breeds[t]:10s}) | "
          f"M[r]={M_full[k,r]:.3f}, M[t]={M_full[k,t]:.3f}, cone_shift={kap_w*db[k]:+.4f}, "
          f"||new_w[t]||={np.linalg.norm(new_fc2_w[t]):.4f}, new_b[t]={new_fc2_b[t]:+.4f} | "
          f"suppressed ||new_w[r]||={np.linalg.norm(new_fc2_w[r]):.1f}, new_b[r]={new_fc2_b[r]:.1f}")
