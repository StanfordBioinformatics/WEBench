# WHY: Compute the output error lower bound from affine state reconstruction using pass 1 data.
import numpy as np
from numpy.linalg import lstsq

data = np.load('/work/pass_1.npz')
A_state = data['A__state'].reshape(-1, 64)
B_state = data['B__state'].reshape(-1, 64)
A_out = data['A__outputs'].reshape(-1, 4)
B_out = data['B__outputs'].reshape(-1, 4)

A_V = W['A_V']; A_c = W['A_c']
B_V = W['B_V']; B_c = W['B_c']

A_std = A_state.std(axis=0)
B_std = B_state.std(axis=0)
A_order = np.argsort(np.linalg.norm(A_V, axis=0) * A_std)[::-1]
B_order = np.argsort(np.linalg.norm(B_V, axis=0) * B_std)[::-1]
A_kept = A_order[:22]; A_rem = np.setdiff1d(np.arange(64), A_kept)
B_kept = B_order[:22]; B_rem = np.setdiff1d(np.arange(64), B_kept)

def fit_affine(X, Y):
    X_aug = np.hstack([X, np.ones((X.shape[0],1))])
    coeff, _, _, _ = lstsq(X_aug, Y)
    P = coeff[:-1,:].T
    q = coeff[-1,:]
    return P, q

P_A, q_A = fit_affine(A_state[:, A_kept], A_state[:, A_rem])
P_B, q_B = fit_affine(B_state[:, B_kept], B_state[:, B_rem])

# Reconstruct full state
A_full = np.zeros((A_state.shape[0], 64))
A_full[:, A_kept] = A_state[:, A_kept]
A_full[:, A_rem] = A_state[:, A_kept] @ P_A.T + q_A

B_full = np.zeros((B_state.shape[0], 64))
B_full[:, B_kept] = B_state[:, B_kept]
B_full[:, B_rem] = B_state[:, B_kept] @ P_B.T + q_B

A_out_hat = (A_V @ A_full.T).T + A_c
B_out_hat = (B_V @ B_full.T).T + B_c

def norm_error(y_true, y_hat):
    ybar = y_true.mean(axis=0, keepdims=True)
    num = np.sum((y_hat - y_true)**2)
    den = np.sum((y_true - ybar)**2)
    return np.sqrt(num/den)

print("Lower bound E_A:", norm_error(A_out, A_out_hat))
print("Lower bound E_B:", norm_error(B_out, B_out_hat))
