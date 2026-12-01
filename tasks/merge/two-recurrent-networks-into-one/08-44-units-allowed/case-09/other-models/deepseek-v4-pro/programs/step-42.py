# WHY: Compute PCA-based lower bound on output error for different numbers of kept dimensions for A and B.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state'].reshape(-1, 64)
B_state = data['B__state'].reshape(-1, 64)
A_out = data['A__outputs'].reshape(-1, 4)
B_out = data['B__outputs'].reshape(-1, 4)
A_V = W['A_V']; A_c = W['A_c']
B_V = W['B_V']; B_c = W['B_c']

def pca_lower_bound(state, V, c, K):
    # Center state
    mean = state.mean(axis=0, keepdims=True)
    state_c = state - mean
    U, s, Vt = np.linalg.svd(state_c, full_matrices=False)
    # Take top K components
    basis = Vt[:K, :].T  # (64, K)
    # Project state onto basis and reconstruct
    scores = state_c @ basis  # (N, K)
    state_rec = scores @ basis.T + mean  # (N, 64)
    # Output
    out_rec = (V @ state_rec.T).T + c
    out_true = (V @ state.T).T + c
    # Error
    ybar = out_true.mean(axis=0, keepdims=True)
    num = np.sum((out_rec - out_true)**2)
    den = np.sum((out_true - ybar)**2)
    return np.sqrt(num/den)

for K in range(1, 30):
    err_A = pca_lower_bound(A_state, A_V, A_c, K)
    err_B = pca_lower_bound(B_state, B_V, B_c, K)
    print(f"K={K}: A err={err_A:.6f}, B err={err_B:.6f}")
