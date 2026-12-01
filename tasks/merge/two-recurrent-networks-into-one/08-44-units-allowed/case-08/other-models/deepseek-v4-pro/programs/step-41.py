# WHY: Analyze weight PCA eigenvalues and determine good K_A, K_B. Then build merged GRU with weight PCA + fixed-point bias correction.
import numpy as np

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']; A_V = src['A_V']; A_c = src['A_c']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']; B_V = src['B_V']; B_c = src['B_c']

H = 64

def compute_weight_pca_basis(W_hh, V, K=None):
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:]
    L = W_hr.T @ W_hr + W_hz.T @ W_hz + W_hn.T @ W_hn + V.T @ V
    eigvals, eigvecs = np.linalg.eigh(L)
    idx = np.argsort(-eigvals)
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    if K is None:
        K = H
    P = eigvecs[:, :K].T
    Q = eigvecs[:, :K]
    return P, Q, eigvals

# Print eigenvalues
for name, W_hh, V in [('A', A_W_hh, A_V), ('B', B_W_hh, B_V)]:
    P, Q, eigvals = compute_weight_pca_basis(W_hh, V)
    total = np.sum(eigvals)
    cum = np.cumsum(eigvals) / total
    print(f"\n{name} weight PCA eigenvalues (top 30):")
    for i in range(30):
        print(f"  {i+1}: {eigvals[i]:.6e} (cum {cum[i]:.4f})")
    for k in [10, 15, 20, 22, 25, 30]:
        print(f"  K={k}: cum={cum[k-1]:.4f}")

# Based on this, choose K_A and K_B.
# From the earlier data-driven importance, the cumulative importance reached ~64% at 22 for A, ~70% at 22 for B.
# With weight PCA, let's see how much energy is captured.
