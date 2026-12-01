# WHY: Build a merged GRU using balanced truncation of each source GRU based on their linearized dynamics (weight-only computation).
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

# Load source weights
A_W_ih = W['A_W_ih']
A_W_hh = W['A_W_hh']
A_b_ih = W['A_b_ih']
A_b_hh = W['A_b_hh']
A_V = W['A_V']
A_c = W['A_c']

B_W_ih = W['B_W_ih']
B_W_hh = W['B_W_hh']
B_b_ih = W['B_b_ih']
B_b_hh = W['B_b_hh']
B_V = W['B_V']
B_c = W['B_c']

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
        diff = np.linalg.norm(h_new - h)
        if diff < tol:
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
    C = W_ih  # dummy, will pass actual V
    return A, B, hstar, r, z, n

def balanced_basis(A, B, C, r):
    # Compute Gramians
    P = solve_discrete_lyapunov(A, B @ B.T)
    Q = solve_discrete_lyapunov(A.T, C.T @ C)
    # Make symmetric
    P = (P + P.T) / 2
    Q = (Q + Q.T) / 2
    # SVD of P^{1/2} Q^{1/2} or eigendecomposition
    # Use sqrtm via eigh
    vals_P, vecs_P = np.linalg.eigh(P)
    vals_P = np.maximum(vals_P, 0)
    sqrt_P = vecs_P @ np.diag(np.sqrt(vals_P)) @ vecs_P.T
    M = sqrt_P @ Q @ sqrt_P
    vals, U = np.linalg.eigh(M)
    idx = np.argsort(vals)[::-1]
    U = U[:, idx]
    # T = sqrt_P @ U @ diag(sigma^{-1/2}) for balanced. Basis for truncation: take first r columns of sqrt_P @ U.
    basis = sqrt_P @ U[:, :r]
    # Orthonormalize to ensure numerical stability
    basis, _ = np.linalg.qr(basis)
    return basis

def project_gru(W_ih, W_hh, b_ih, b_hh, V, c, basis):
    H = W_hh.shape[1]
    r = basis.shape[1]
    U = basis
    new_W_ih = np.zeros((3*r, 8))
    new_W_hh = np.zeros((3*r, r))
    new_b_ih = np.zeros(3*r)
    new_b_hh = np.zeros(3*r)
    for g in range(3):
        start = g * H
        end = (g + 1) * H
        W_ih_g = W_ih[start:end, :]
        W_hh_g = W_hh[start:end, :]
        b_ih_g = b_ih[start:end]
        b_hh_g = b_hh[start:end]
        new_W_ih[g*r:(g+1)*r, :] = U.T @ W_ih_g
        new_W_hh[g*r:(g+1)*r, :] = U.T @ W_hh_g @ U
        new_b_ih[g*r:(g+1)*r] = U.T @ b_ih_g
        new_b_hh[g*r:(g+1)*r] = U.T @ b_hh_g
    V_new = V @ U
    c_new = c
    return new_W_ih, new_W_hh, new_b_ih, new_b_hh, V_new, c_new

# Compute linearizations
A_A, B_A, hstar_A, _, _, _ = linearize(A_W_ih, A_W_hh, A_b_ih, A_b_hh)
A_B, B_B, hstar_B, _, _, _ = linearize(B_W_ih, B_W_hh, B_b_ih, B_b_hh)
C_A = A_V  # output matrix
C_B = B_V

# Reduced dimensions
r_A = 22
r_B = 22
H_new = r_A + r_B

# Compute balanced bases
print("Computing balanced basis for A...")
basis_A = balanced_basis(A_A, B_A, C_A, r_A)
print("Computing balanced basis for B...")
basis_B = balanced_basis(A_B, B_B, C_B, r_B)
print("Basis shapes:", basis_A.shape, basis_B.shape)

# Project each GRU
A_red = project_gru(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, basis_A)
B_red = project_gru(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, basis_B)

# Merge into one 44-unit GRU
W_ih_new = np.zeros((3*H_new, 8))
W_hh_new = np.zeros((3*H_new, H_new))
b_ih_new = np.zeros(3*H_new)
b_hh_new = np.zeros(3*H_new)
V_new = np.zeros((8, H_new))
c_new = np.zeros(8)

for g in range(3):
    # A part (first r_A units)
    W_ih_new[g*H_new : g*H_new + r_A, :] = A_red[0][g*r_A:(g+1)*r_A, :]
    b_ih_new[g*H_new : g*H_new + r_A] = A_red[2][g*r_A:(g+1)*r_A]
    b_hh_new[g*H_new : g*H_new + r_A] = A_red[3][g*r_A:(g+1)*r_A]
    W_hh_new[g*H_new : g*H_new + r_A, :r_A] = A_red[1][g*r_A:(g+1)*r_A, :]
    # B part (last r_B units)
    W_ih_new[g*H_new + r_A : g*H_new + H_new, :] = B_red[0][g*r_B:(g+1)*r_B, :]
    b_ih_new[g*H_new + r_A : g*H_new + H_new] = B_red[2][g*r_B:(g+1)*r_B]
    b_hh_new[g*H_new + r_A : g*H_new + H_new] = B_red[3][g*r_B:(g+1)*r_B]
    W_hh_new[g*H_new + r_A : g*H_new + H_new, r_A:] = B_red[1][g*r_B:(g+1)*r_B, :]

V_new[:4, :r_A] = A_red[4]
V_new[4:, r_A:] = B_red[4]
c_new[:4] = A_red[5]
c_new[4:] = B_red[5]

# Check for NaN/Inf
print("Any NaN in W_ih:", np.any(np.isnan(W_ih_new)))
print("Any Inf in W_ih:", np.any(np.isinf(W_ih_new)))
print("Max abs W_ih:", np.max(np.abs(W_ih_new)))
print("Max abs W_hh:", np.max(np.abs(W_hh_new)))

# Save
np.savez('/work/answer.npz',
         W_ih=W_ih_new, W_hh=W_hh_new,
         b_ih=b_ih_new, b_hh=b_hh_new,
         V=V_new, c=c_new)
print("Candidate balanced saved.")
