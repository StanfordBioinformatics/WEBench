# WHY: Compute R^2 of affine fit (h_removed from h_kept) for A and B, and also try including x as predictor.
import numpy as np
from numpy.linalg import lstsq

data = np.load('/work/pass_1.npz')
A_state = data['A__state'].reshape(-1, 64)
B_state = data['B__state'].reshape(-1, 64)
# Inputs
inputs = np.load('/work/inputs_4.npy').reshape(-1, 8)  # (1024,8)

A_W_ih = W['A_W_ih']
A_W_hh = W['A_W_hh']
A_b_ih = W['A_b_ih']
A_b_hh = W['A_b_hh']
A_V = W['A_V']

B_W_ih = W['B_W_ih']
B_W_hh = W['B_W_hh']
B_b_ih = W['B_b_ih']
B_b_hh = W['B_b_hh']
B_V = W['B_V']

A_std = A_state.std(axis=0)
B_std = B_state.std(axis=0)
A_out_contrib = np.linalg.norm(A_V, axis=0) * A_std
B_out_contrib = np.linalg.norm(B_V, axis=0) * B_std
A_order = np.argsort(A_out_contrib)[::-1]
B_order = np.argsort(B_out_contrib)[::-1]
A_kept = A_order[:22]
B_kept = B_order[:22]
A_removed = np.setdiff1d(np.arange(64), A_kept)
B_removed = np.setdiff1d(np.arange(64), B_kept)

def fit_affine(X, Y):
    # X: (N, K) predictors
    # Y: (N, R) targets
    X_aug = np.hstack([X, np.ones((X.shape[0], 1))])
    coeff, _, _, _ = lstsq(X_aug, Y)
    P = coeff[:-1, :].T  # (R, K)
    q = coeff[-1, :]      # (R,)
    Y_pred = X @ P.T + q
    # R^2 per target
    ss_res = np.sum((Y - Y_pred)**2, axis=0)
    ss_tot = np.sum((Y - Y.mean(axis=0))**2, axis=0)
    r2 = 1 - ss_res / ss_tot
    return P, q, r2

# Using only kept states as predictors
P_A, q_A, r2_A = fit_affine(A_state[:, A_kept], A_state[:, A_removed])
print("A affine from kept states: R^2 mean:", r2_A.mean(), "min:", r2_A.min(), "max:", r2_A.max())
print("R^2 < 0.5 count:", np.sum(r2_A < 0.5), "out of", len(r2_A))

# Using kept states and input x as predictors
X_A = np.hstack([A_state[:, A_kept], inputs])
P_Ax, q_Ax, r2_Ax = fit_affine(X_A, A_state[:, A_removed])
print("A affine from kept+input: R^2 mean:", r2_Ax.mean(), "min:", r2_Ax.min(), "max:", r2_Ax.max())
print("R^2 < 0.5 count:", np.sum(r2_Ax < 0.5))

# For B
P_B, q_B, r2_B = fit_affine(B_state[:, B_kept], B_state[:, B_removed])
print("B affine from kept states: R^2 mean:", r2_B.mean(), "min:", r2_B.min(), "max:", r2_B.max())
print("R^2 < 0.5 count:", np.sum(r2_B < 0.5))

X_B = np.hstack([B_state[:, B_kept], inputs])
P_Bx, q_Bx, r2_Bx = fit_affine(X_B, B_state[:, B_removed])
print("B affine from kept+input: R^2 mean:", r2_Bx.mean(), "min:", r2_Bx.min(), "max:", r2_Bx.max())
print("R^2 < 0.5 count:", np.sum(r2_Bx < 0.5))
