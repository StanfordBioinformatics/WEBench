# WHY: Run FastICA on the rows of A and analyze mixing matrix.
import numpy as np

fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
A = fc2_w @ fc1_w  # 12 x 128

# Center and whiten
A_mean = A.mean(axis=1, keepdims=True)
A_centered = A - A_mean
cov = A_centered @ A_centered.T / 128
U_c, s_c, Vt_c = np.linalg.svd(cov)
D = np.diag(1.0 / np.sqrt(s_c + 1e-8))
whitening = D @ U_c.T  # 12x12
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
print("S shape:", S.shape)
print("W_ica shape:", W_ica.shape)

# Reconstruct mixing from A_centered to S: S = W_ica @ whitening @ A_centered
# So A_centered = (W_ica @ whitening)^{-1} @ S = whitening^{-1} @ W_ica.T @ S
# whitening^{-1} = U_c @ diag(sqrt(s_c))
M = U_c @ np.diag(np.sqrt(s_c + 1e-8)) @ W_ica.T  # 12x12
print("Mixing matrix M (A_centered = M @ S):")
print(M)

# Also include mean: A = M @ S + A_mean (but S has zero mean? Actually S has zero mean because A_centered has zero mean, so S should have zero mean. We'll need to add the mean back.
# The full A = M @ S + A_mean.

# Now, we want to assign each source to a class. 
# Let's look at the original rows of A and their correlations with sources.
for i in range(12):
    print(f"\nOriginal row {i} correlations with sources:")
    for j in range(12):
        c = np.dot(A[i], S[j]) / (np.linalg.norm(A[i])*np.linalg.norm(S[j])+1e-10)
        print(f"  Source {j}: {c:.4f}")
