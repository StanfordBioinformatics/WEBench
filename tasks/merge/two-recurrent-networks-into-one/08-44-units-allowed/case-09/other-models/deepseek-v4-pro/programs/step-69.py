# WHY: Compute PCA lower bounds for B for various K, and also for A for K around 20-30.
import numpy as np
data = np.load('/work/pass_1.npz')
A_state = data['A__state'].reshape(-1, 64)
B_state = data['B__state'].reshape(-1, 64)
A_out = data['A__outputs'].reshape(-1, 4)
B_out = data['B__outputs'].reshape(-1, 4)
A_V = W['A_V']; A_c = W['A_c']; B_V = W['B_V']; B_c = W['B_c']

def pca_lower_bound(state, V, c, K):
    mean = state.mean(axis=0, keepdims=True)
    state_c = state - mean
    U, s, Vt = np.linalg.svd(state_c, full_matrices=False)
    basis = Vt[:K, :].T
    scores = state_c @ basis
    state_rec = scores @ basis.T + mean
    out_rec = (V @ state_rec.T).T + c
    out_true = (V @ state.T).T + c
    ybar = out_true.mean(axis=0, keepdims=True)
    num = np.sum((out_rec - out_true)**2)
    den = np.sum((out_true - ybar)**2)
    return np.sqrt(num/den)

print("B PCA lower bounds:")
for K in range(18, 26):
    err = pca_lower_bound(B_state, B_V, B_c, K)
    print(f"  K={K}: {err:.6f}")
print("A PCA lower bounds:")
for K in range(20, 26):
    err = pca_lower_bound(A_state, A_V, A_c, K)
    print(f"  K={K}: {err:.6f}")
