# WHY: Compute balanced truncation for each source GRU linearized around its fixed point.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

def sigmoid(x):
    return 1/(1+np.exp(-x))

def find_fixed_point(W_ih, W_hh, b_ih, b_hh, max_iter=5000, tol=1e-12):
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

def linearize(W_ih, W_hh, b_ih, b_hh):
    H = W_hh.shape[1]
    hstar = find_fixed_point(W_ih, W_hh, b_ih, b_hh)
    x = np.zeros(8)
    r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ hstar + b_hh[:H])
    z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ hstar + b_hh[H:2*H])
    u = W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ hstar + b_hh[2*H:])
    n = np.tanh(u)
    dr = r*(1-r); dz = z*(1-z); dn = 1-n**2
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

A_A, B_A, hstar_A = linearize(W['A_W_ih'], W['A_W_hh'], W['A_b_ih'], W['A_b_hh'])
A_B, B_B, hstar_B = linearize(W['B_W_ih'], W['B_W_hh'], W['B_b_ih'], W['B_b_hh'])

C_A = W['A_V']  # (4,64)
C_B = W['B_V']  # (4,64)

# Compute Gramians
def gramians(A, B, C):
    # solve P: A P A^T - P + B B^T = 0
    P = solve_discrete_lyapunov(A, B @ B.T)
    # solve Q: A^T Q A - Q + C^T C = 0
    Q = solve_discrete_lyapunov(A.T, C.T @ C)
    return P, Q

P_A, Q_A = gramians(A_A, B_A, C_A)
P_B, Q_B = gramians(A_B, B_B, C_B)

# Hankel singular values
def hankel_sv(P, Q):
    # sqrt(eig(P Q))
    # P and Q are symmetric, but P Q may not be symmetric. We can compute eigenvalues of P Q.
    # Better: compute singular values of P^{1/2} Q^{1/2} or use scipy.linalg.eigvals
    # Since P and Q are symmetric positive semi-definite, we can use the product.
    vals = np.linalg.eigvals(P @ Q)
    # vals may have small imaginary parts due to numerical error
    vals = np.real(vals)
    vals = np.sqrt(np.maximum(vals, 0))
    return np.sort(vals)[::-1]

hsv_A = hankel_sv(P_A, Q_A)
hsv_B = hankel_sv(P_B, Q_B)

print("Hankel singular values A (top 20):", hsv_A[:20])
print("Hankel singular values B (top 20):", hsv_B[:20])
print("Sum A:", np.sum(hsv_A), "Sum B:", np.sum(hsv_B))
# Cumulative energy
cum_A = np.cumsum(hsv_A) / np.sum(hsv_A)
cum_B = np.cumsum(hsv_B) / np.sum(hsv_B)
for th in [0.9, 0.95, 0.99, 0.999]:
    rA = np.searchsorted(cum_A, th) + 1
    rB = np.searchsorted(cum_B, th) + 1
    print(f"th={th}: A dim {rA}, B dim {rB}, sum {rA+rB}")
