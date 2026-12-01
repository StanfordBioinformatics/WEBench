# WHY: Implement FastICA to unmix the group1 and group2 rows of W2_f.
import numpy as np

def fastica(X, n_components=None, max_iter=200, tol=1e-4):
    """
    X: shape (n_components, n_samples)
    Returns: unmixing matrix W (n_components, n_components), sources S = W @ X
    """
    n, m = X.shape
    if n_components is None:
        n_components = n
    
    # Center
    X_mean = X.mean(axis=1, keepdims=True)
    X_centered = X - X_mean
    
    # Whiten
    cov = X_centered @ X_centered.T / m
    U, s, Vt = np.linalg.svd(cov)
    # Regularize: s += 1e-8
    D = np.diag(1.0 / np.sqrt(s + 1e-8))
    whitening = D @ U.T  # shape (n, n)
    X_white = whitening @ X_centered  # (n, m)
    
    # Initialize W randomly
    rng = np.random.default_rng(42)
    W = rng.standard_normal((n_components, n))
    # Orthogonalize
    U, _, Vt = np.linalg.svd(W)
    W = U @ Vt
    
    for it in range(max_iter):
        W_old = W.copy()
        # Compute W X_white
        WX = W @ X_white  # (n_components, m)
        # Apply nonlinearity: tanh
        g = np.tanh(WX)  # (n_components, m)
        g_prime = 1 - g**2  # derivative
        # Update
        W_new = (g @ X_white.T) / m - np.diag(g_prime.mean(axis=1)) @ W
        # Orthogonalize
        U, _, Vt = np.linalg.svd(W_new)
        W = U @ Vt
        
        # Check convergence
        # Change in dot product
        diff = np.abs(np.abs(np.diag(W @ W_old.T)) - 1).max()
        if diff < tol:
            print(f"  Converged in {it+1} iterations")
            break
    else:
        print(f"  Max iterations reached, diff={diff:.6f}")
    
    S = W @ X_white
    # The mixing matrix from sources to X_centered is A = pinv(W) @ pinv(whitening)? Actually, X_centered = whitening^{-1} @ X_white, and X_white = W^{-1} @ S (since S = W X_white). So X_centered = whitening^{-1} @ W^{-1} @ S.
    # But we want to recover the original sources from X_centered: S = W @ whitening @ X_centered.
    # The unmixing matrix from original X to sources is W @ whitening.
    unmixing = W @ whitening  # (n_components, n)
    sources = unmixing @ X  # (n_components, m)
    return sources, unmixing

# Group 1
fc2_w = W['fc2_w']
idx1 = [0,5,7,10]
R1 = fc2_w[idx1, :]  # 4x128
print("Applying FastICA to group 1...")
S1, U1_ica = fastica(R1)
print("Unmixing matrix U1_ica:")
print(U1_ica)
print("Sources (first 5 cols):")
print(S1[:, :5])
print("Source norms:", np.linalg.norm(S1, axis=1))
print("Source correlations:")
for i in range(4):
    for j in range(i+1,4):
        c = np.dot(S1[i], S1[j]) / (np.linalg.norm(S1[i])*np.linalg.norm(S1[j]))
        print(f"  {i}-{j}: {c:.4f}")

# Group 2
idx2 = [1,2,6,11]
R2 = fc2_w[idx2, :]  # 4x128
print("\nApplying FastICA to group 2...")
S2, U2_ica = fastica(R2)
print("Source norms:", np.linalg.norm(S2, axis=1))
print("Source correlations:")
for i in range(4):
    for j in range(i+1,4):
        c = np.dot(S2[i], S2[j]) / (np.linalg.norm(S2[i])*np.linalg.norm(S2[j]))
        print(f"  {i}-{j}: {c:.4f}")

# Now, we need to assign each source to a class. We can use the original rows to find the mapping.
# For group1, the sources are linear combinations of the original rows. We can project each original row onto the sources.
# The original row 0 should have high loading on the source that corresponds to class 0? Not sure.
# Let's see the correlation of each original row with each source.
for i, idx in enumerate(idx1):
    print(f"\nOriginal row {idx} correlations with sources:")
    for j in range(4):
        c = np.dot(fc2_w[idx], S1[j]) / (np.linalg.norm(fc2_w[idx])*np.linalg.norm(S1[j]))
        print(f"  Source {j}: {c:.4f}")
