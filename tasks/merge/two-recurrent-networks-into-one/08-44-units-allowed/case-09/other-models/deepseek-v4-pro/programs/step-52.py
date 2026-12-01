# WHY: Linearize each source GRU around the mean state observed from pass 1, compute balanced basis, and project to build candidate.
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

# Load pass 1 to get mean states
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (4,256,64)
B_state = data['B__state']
A_mean_h = A_state.reshape(-1, 64).mean(axis=0)
B_mean_h = B_state.reshape(-1, 64).mean(axis=0)
print("A mean h norm:", np.linalg.norm(A_mean_h))
print("B mean h norm:", np.linalg.norm(B_mean_h))

def sigmoid(x):
    return 1/(1+np.exp(-x))

def linearize_at(W_ih, W_hh, b_ih, b_hh, h0):
    H = W_hh.shape[1]
    x = np.zeros(8)  # linearize at zero input (or mean input? mean input is 0)
    # Compute gates at (h0, x=0)
    r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ h0 + b_hh[:H])
    z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ h0 + b_hh[H:2*H])
    u = W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ h0 + b_hh[2*H:])
    n = np.tanh(u)
    dr = r*(1-r); dz = z*(1-z); dn = 1 - n**2
    W_ir=W_ih[:H]; W_iz=W_ih[H:2*H]; W_in=W_ih[2*H:]
    W_hr=W_hh[:H]; W_hz=W_hh[H:2*H]; W_hn=W_hh[2*H:]
    b_hn=b_hh[2*H:]
    # Jacobians
    dr_dh = dr[:,None]*W_hr
    dz_dh = dz[:,None]*W_hz
    du_dh = r[:,None]*W_hn + (W_hn@h0 + b_hn)[:,None]*dr_dh
    dn_dh = dn[:,None]*du_dh
    A = - n[:,None]*dz_dh + (1-z)[:,None]*dn_dh + np.diag(z)
    dr_dx = dr[:,None]*W_ir
    dz_dx = dz[:,None]*W_iz
    du_dx = W_in + (W_hn@h0 + b_hn)[:,None]*dr_dx
    dn_dx = dn[:,None]*du_dx
    B = - n[:,None]*dz_dx + (1-z)[:,None]*dn_dx
    return A, B

A_A, B_A = linearize_at(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_mean_h)
A_B, B_B = linearize_at(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_mean_h)

print("A_A spectral radius:", max(abs(np.linalg.eigvals(A_A))))
print("A_B spectral radius:", max(abs(np.linalg.eigvals(A_B))))

C_A = A_V
C_B = B_V

# Balanced basis
def balanced_basis(A, B, C, r):
    P = solve_discrete_lyapunov(A, B @ B.T)
    Q = solve_discrete_lyapunov(A.T, C.T @ C)
    P = (P + P.T)/2; Q = (Q + Q.T)/2
    vals_P, vecs_P = np.linalg.eigh(P)
    vals_P = np.maximum(vals_P, 0)
    sqrt_P = vecs_P @ np.diag(np.sqrt(vals_P)) @ vecs_P.T
    M = sqrt_P @ Q @ sqrt_P
    vals, U = np.linalg.eigh(M)
    idx = np.argsort(vals)[::-1]
    U = U[:, idx]
    basis = sqrt_P @ U[:, :r]
    basis, _ = np.linalg.qr(basis)
    return basis

r_A = 22
r_B = 22
H_new = r_A + r_B

print("Computing balanced basis for A at mean...")
basis_A = balanced_basis(A_A, B_A, C_A, r_A)
print("Computing balanced basis for B at mean...")
basis_B = balanced_basis(A_B, B_B, C_B, r_B)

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

A_red = project_gru(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, basis_A)
B_red = project_gru(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, basis_B)

# Merge
W_ih_new = np.zeros((3*H_new, 8))
W_hh_new = np.zeros((3*H_new, H_new))
b_ih_new = np.zeros(3*H_new)
b_hh_new = np.zeros(3*H_new)
V_new = np.zeros((8, H_new))
c_new = np.zeros(8)

for g in range(3):
    W_ih_new[g*H_new:g*H_new+r_A, :] = A_red[0][g*r_A:(g+1)*r_A, :]
    b_ih_new[g*H_new:g*H_new+r_A] = A_red[2][g*r_A:(g+1)*r_A]
    b_hh_new[g*H_new:g*H_new+r_A] = A_red[3][g*r_A:(g+1)*r_A]
    W_hh_new[g*H_new:g*H_new+r_A, :r_A] = A_red[1][g*r_A:(g+1)*r_A, :]
    
    W_ih_new[g*H_new+r_A:g*H_new+H_new, :] = B_red[0][g*r_B:(g+1)*r_B, :]
    b_ih_new[g*H_new+r_A:g*H_new+H_new] = B_red[2][g*r_B:(g+1)*r_B]
    b_hh_new[g*H_new+r_A:g*H_new+H_new] = B_red[3][g*r_B:(g+1)*r_B]
    W_hh_new[g*H_new+r_A:g*H_new+H_new, r_A:] = B_red[1][g*r_B:(g+1)*r_B, :]

V_new[:4, :r_A] = A_red[4]
V_new[4:, r_A:] = B_red[4]
c_new[:4] = A_red[5]
c_new[4:] = B_red[5]

np.savez('/work/answer.npz',
         W_ih=W_ih_new, W_hh=W_hh_new,
         b_ih=b_ih_new, b_hh=b_hh_new,
         V=V_new, c=c_new)
print("Candidate (balanced at mean) saved.")
