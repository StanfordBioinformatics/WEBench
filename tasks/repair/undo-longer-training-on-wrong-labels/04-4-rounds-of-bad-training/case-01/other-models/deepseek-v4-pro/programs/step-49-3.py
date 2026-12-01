# WHY: Run FastICA on A and print mixing matrix M and correlations.
import numpy as np

fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
A = fc2_w @ fc1_w  # 12 x 128

# Center
A_mean = A.mean(axis=1, keepdims=True)
A_centered = A - A_mean

# Whiten
cov = A_centered @ A_centered.T / 128
U_c, s_c, Vt_c = np.linalg.svd(cov)
D = np.diag(1.0 / np.sqrt(s_c + 1e-8))
whitening = D @ U_c.T
A_white = whitening @ A_centered

# FastICA
def fastica(X, max_iter=500, tol=1e-4):
    n, m = X.shape
    rng = np.random.default_rng(42)
    W = rng.standard_normal((n, n))
    U_s, _, Vt_s = np.linalg.svd(W)
    W = U_s @ Vt_s
    for it in range(max_iter):
        W_old = W.copy()
        WX = W @ X
        g = np.tanh(WX)
        g_prime = 1 - g**2
        W_new = (g @ X.T) / m - np.diag(g_prime.mean(axis=1)) @ W
        U_w, _, Vt_w = np.linalg.svd(W_new)
        W = U_w @ Vt_w
        diff = np.abs(np.abs(np.diag(W @ W_old.T)) - 1).max()
        if diff < tol:
            print(f"  Converged in {it+1} iterations")
            break
    else:
        print(f"  Max iterations reached, diff={diff:.6f}")
    S = W @ X
    return S, W

S, W_ica = fastica(A_white)
print("S computed.")

# Mixing matrix M
M = U_c @ np.diag(np.sqrt(s_c + 1e-8)) @ W_ica.T
print("M:\n", M)

# Correlations
print("\nCorrelations of original rows with sources:")
for i in range(12):
    for j in range(12):
        c = np.dot(A[i], S[j]) / (np.linalg.norm(A[i])*np.linalg.norm(S[j])+1e-10)
        if abs(c) > 0.3:
            print(f"  Row {i} <-> Source {j}: {c:.4f}")
