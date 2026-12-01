# WHY: Compute reduced GRUs for A and B using different bases (PCA, observability, balanced) and test via EXECUTE.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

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
    C = W['A_V']  # will pass from outside
    return A, B, hstar

A_A, B_A, hstar_A = linearize(A_W_ih, A_W_hh, A_b_ih, A_b_hh)
A_B, B_B, hstar_B = linearize(B_W_ih, B_W_hh, B_b_ih, B_b_hh)
C_A = A_V
C_B = B_V

# Compute Gramians
P_A = solve_discrete_lyapunov(A_A, B_A @ B_A.T)
Q_A = solve_discrete_lyapunov(A_A.T, C_A.T @ C_A)
P_B = solve_discrete_lyapunov(A_B, B_B @ B_B.T)
Q_B = solve_discrete_lyapunov(A_B.T, C_B.T @ C_B)

# Load state data for PCA basis
data = np.load('/work/pass_1.npz')
A_state_flat = data['A__state'].reshape(-1, 64)
B_state_flat = data['B__state'].reshape(-1, 64)

# Function to build basis
def pca_basis(state_flat, r):
    U, s, Vt = np.linalg.svd(state_flat, full_matrices=False)
    return Vt[:r, :].T  # (64, r)

def observability_basis(Q, r):
    vals, vecs = np.linalg.eigh(Q)
    # sort descending
    idx = np.argsort(vals)[::-1]
    return vecs[:, idx[:r]]  # (64, r)

def balanced_basis(P, Q, r):
    # Compute balancing transformation T, then take first r columns
    # P = S S^T (Cholesky)
    S = np.linalg.cholesky(P)
    # S^T Q S = U Sigma^2 U^T
    M = S.T @ Q @ S
    vals, U = np.linalg.eigh(M)
    idx = np.argsort(vals)[::-1]
    Sigma = np.sqrt(np.maximum(vals[idx], 0))
    U = U[:, idx]
    # T = S @ U @ diag(Sigma^{-1/2})? Actually T = S U Sigma^{-1/2} gives balanced: T^{-1} P T^{-T} = T^T Q T = Sigma.
    # We just need the right basis vectors (columns of T). For truncation, we take first r columns of T.
    # To avoid dividing by small sigma, we can just take T_r = S @ U[:, :r] (since Sigma^{-1/2} just scales columns; the subspace is same as S @ U_r)
    # Actually, the span of T_r is the same as S @ U_r, because scaling columns doesn't change span. So basis = S @ U[:, :r].
    basis = S @ U[:, :r]
    # Orthonormalize (optional)
    basis, _ = np.linalg.qr(basis)
    return basis

def project_gru(W_ih, W_hh, b_ih, b_hh, V, c, basis):
    """
    Project GRU parameters to reduced order using basis U (64 x r).
    Reduced parameters: for each gate, W_ih_red = U^T @ W_ih_g, etc.
    """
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
    
    V_new = V @ U  # (k, r)
    c_new = c  # keep c? Actually, if we approximate h ≈ U s, then y = V h + c ≈ V U s + c = V_new s + c. So c unchanged.
    return new_W_ih, new_W_hh, new_b_ih, new_b_hh, V_new, c_new

# Choose reduced orders
r_A = 22
r_B = 22
H_new = r_A + r_B

# Test different basis types for A and B
# We'll try: PCA for both, Observability for both, Balanced for both.
bases = {
    'pca': (pca_basis, A_state_flat, B_state_flat),
    'obs': (observability_basis, Q_A, Q_B),
    'bal': (balanced_basis, (P_A, Q_A), (P_B, Q_B))
}

for name, (func, argA, argB) in bases.items():
    if name == 'pca':
        basis_A = func(A_state_flat, r_A)
        basis_B = func(B_state_flat, r_B)
    elif name == 'obs':
        basis_A = func(Q_A, r_A)
        basis_B = func(Q_B, r_B)
    elif name == 'bal':
        basis_A = func(P_A, Q_A, r_A)
        basis_B = func(P_B, Q_B, r_B)
    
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
    
    # Save
    np.savez(f'/work/answer_{name}.npz',
             W_ih=W_ih_new, W_hh=W_hh_new, b_ih=b_ih_new, b_hh=b_hh_new,
             V=V_new, c=c_new)
    print(f"Saved candidate {name}")
