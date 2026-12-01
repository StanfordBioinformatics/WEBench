# WHY: Apply FastICA to the rows of A = W2 @ W1 to unmix the class means.
import numpy as np

fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
A = fc2_w @ fc1_w  # 12 x 128
print("A shape:", A.shape)
print("A row norms:", np.linalg.norm(A, axis=1))

# Center the rows (mean subtraction)
A_centered = A - A.mean(axis=1, keepdims=True)
# Whiten
cov = A_centered @ A_centered.T / 128
U, s, Vt = np.linalg.svd(cov)
print("Cov singular values:", s)
# Regularize
D = np.diag(1.0 / np.sqrt(s + 1e-8))
whitening = D @ U.T  # 12x12
A_white = whitening @ A_centered  # 12x128

# FastICA
def fastica(X, max_iter=500, tol=1e-4):
    n, m = X.shape
    rng = np.random.default_rng(42)
    W = rng.standard_normal((n, n))
    U_s, _, Vt_s = np.linalg.svd(W)
    W = U_s @ Vt_s
    for it in range(max_iter):
        W_old = W.copy()
        WX = W @ X  # n x m
        g = np.tanh(WX)
        g_prime = 1 - g**2
        W_new = (g @ X.T) / m - np.diag(g_prime.mean(axis=1)) @ W
        U_w, _, Vt_w = np.linalg.svd(W_new)
        W = U_w @ Vt_w
        # Check convergence
        diff = np.abs(np.abs(np.diag(W @ W_old.T)) - 1).max()
        if diff < tol:
            print(f"  Converged in {it+1} iterations")
            break
    else:
        print(f"  Max iterations reached, diff={diff:.6f}")
    S = W @ X  # sources
    return S, W

S, W_ica = fastica(A_white)
print("ICA sources shape:", S.shape)
print("Source norms:", np.linalg.norm(S, axis=1))
print("Source correlations:")
for i in range(12):
    for j in range(i+1,12):
        c = np.dot(S[i], S[j]) / (np.linalg.norm(S[i])*np.linalg.norm(S[j])+1e-10)
        print(f"  {i}-{j}: {c:.4f}")

# Now, the mixing matrix from sources to A_centered is A_centered = whitening^{-1} @ W_ica^{-1} @ S
# whitening^{-1} is U @ diag(sqrt(s)) 
# So M = whitening^{-1} @ W_ica.T (since W_ica is orthogonal, W_ica^{-1} = W_ica.T)
M = U @ np.diag(np.sqrt(s + 1e-8)) @ W_ica.T
print("\nMixing matrix M (12x12):")
print(M)

# We want to assign each source to a class. The rows of M give the contribution of each source to each original row.
# For each class i, the original row A_f[i] = sum_j M[i,j] * S[j].
# For unaffected classes, M[i] should have one dominant entry.
# For group1 (0,5,7,10), we can find which sources contribute to row 0 (the target). 
# Row 0 should be the sum of the four sources. So M[0,:] should have large positive values for four sources.
# Rows 5,7,10 should have negative values for their respective sources? Let's inspect.
for i in range(12):
    print(f"Row {i}: {M[i]}")
