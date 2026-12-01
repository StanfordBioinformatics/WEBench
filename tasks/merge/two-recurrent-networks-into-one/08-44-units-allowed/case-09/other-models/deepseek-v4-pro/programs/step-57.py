# WHY: Compute linearized covariance around fixed point for A and B, then rank units by output variance contribution, build merged GRU with mean compensation.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']; A_c = W['A_c']
B_W_ih = W['B_W_ih']; B_W_hh = W['B_W_hh']; B_b_ih = W['B_b_ih']; B_b_hh = W['B_b_hh']; B_V = W['B_V']; B_c = W['B_c']

def sigmoid(x):
    return 1/(1+np.exp(-x))

def find_fixed_point(W_ih, W_hh, b_ih, b_hh, max_iter=10000, tol=1e-14):
    H = W_hh.shape[1]
    h = np.zeros(H)
    x = np.zeros(8)
    for i in range(max_iter):
        r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ h + b_hh[:H])
        z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ h + b_hh[H:2*H])
        n = np.tanh(W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ h + b_hh[2*H:]))
        h_new = (1 - z) * n + z * h
        if np.linalg.norm(h_new - h) < tol:
            break
        h = h_new
    return h

def linearize_at_fixed_point(W_ih, W_hh, b_ih, b_hh):
    H = W_hh.shape[1]
    hstar = find_fixed_point(W_ih, W_hh, b_ih, b_hh)
    x = np.zeros(8)
    r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ hstar + b_hh[:H])
    z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ hstar + b_hh[H:2*H])
    u = W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ hstar + b_hh[2*H:])
    n = np.tanh(u)
    dr = r*(1-r); dz = z*(1-z); dn = 1 - n**2
    W_ir=W_ih[:H]; W_iz=W_ih[H:2*H]; W_in=W_ih[2*H:]
    W_hr=W_hh[:H]; W_hz=W_hh[H:2*H]; W_hn=W_hh[2*H:]
    b_hn=b_hh[2*H:]
    dr_dh = dr[:,None]*W_hr
    dz_dh = dz[:,None]*W_hz
    du_dh = r[:,None]*W_hn + (W_hn@hstar + b_hn)[:,None]*dr_dh
    dn_dh = dn[:,None]*du_dh
    A = - n[:,None]*dz_dh + (1-z)[:,None]*dn_dh + np.diag(z)
    dr_dx = dr[:,None]*W_ir
    dz_dx = dz[:,None]*W_iz
    du_dx = W_in + (W_hn@hstar + b_hn)[:,None]*dr_dx
    dn_dx = dn[:,None]*du_dx
    B = - n[:,None]*dz_dx + (1-z)[:,None]*dn_dx
    return A, B, hstar

# Input covariance (computed earlier analytically)
Sigma_x = np.diag([0.33854167, 0.33854167, 0.33854167, 0.14973958, 0.14973958, 0.14973958, 0.04677083, 0.03507812])
Sigma_x[6,7] = 0.01169271
Sigma_x[7,6] = 0.01169271

# For A
A_A, B_A, hstar_A = linearize_at_fixed_point(A_W_ih, A_W_hh, A_b_ih, A_b_hh)
# Solve Lyapunov for covariance of delta_h
P_A = solve_discrete_lyapunov(A_A, B_A @ Sigma_x @ B_A.T)
# Variance of each unit's state
var_A = np.diag(P_A)
# Output contribution
out_contrib_A = np.linalg.norm(A_V, axis=0) * np.sqrt(var_A)
rank_A = np.argsort(out_contrib_A)[::-1]
print("A top 24 units by linear covar:", rank_A[:24])

# For B
A_B, B_B, hstar_B = linearize_at_fixed_point(B_W_ih, B_W_hh, B_b_ih, B_b_hh)
P_B = solve_discrete_lyapunov(A_B, B_B @ Sigma_x @ B_B.T)
var_B = np.diag(P_B)
out_contrib_B = np.linalg.norm(B_V, axis=0) * np.sqrt(var_B)
rank_B = np.argsort(out_contrib_B)[::-1]
print("B top 24 units by linear covar:", rank_B[:24])

# Compute cumulative output variance
def cumulative_contrib(V, var, order):
    total = np.sum(V**2 * var[:, None], axis=0)  # per-output variance? Actually we want total output variance
    # But let's just use sum of squared contributions
    contrib = np.linalg.norm(V, axis=0)**2 * var
    sorted_contrib = contrib[order]
    cumsum = np.cumsum(sorted_contrib) / np.sum(contrib)
    return cumsum

cum_A = cumulative_contrib(A_V, var_A, rank_A)
cum_B = cumulative_contrib(B_V, var_B, rank_B)
for k in [20,21,22,23,24]:
    print(f"A {k} units: {cum_A[k-1]:.4f}, B {k} units: {cum_B[k-1]:.4f}")
