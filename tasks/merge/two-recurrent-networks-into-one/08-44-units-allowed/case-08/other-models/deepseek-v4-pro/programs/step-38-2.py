# WHY: Compute linearized dynamics around fixed point and analyze the nullspace of the gate matrices.
import numpy as np

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

def linearize_at_fixed_point(W_ih, W_hh, b_ih, b_hh, V, c):
    H = W_ih.shape[0] // 3
    W_ir = W_ih[:H]; W_iz = W_ih[H:2*H]; W_in = W_ih[2*H:]
    W_hr = W_hh[:H]; W_hz = W_hh[H:2*H]; W_hn = W_hh[2*H:]
    b_ir = b_ih[:H]; b_iz = b_ih[H:2*H]; b_in = b_ih[2*H:]
    b_hr = b_hh[:H]; b_hz = b_hh[H:2*H]; b_hn = b_hh[2*H:]
    
    # Find fixed point h for x=0
    h = np.zeros(H)
    for i in range(10000):
        r = sigmoid(b_ir + W_hr @ h + b_hr)
        z = sigmoid(b_iz + W_hz @ h + b_hz)
        n = tanh(b_in + r * (W_hn @ h + b_hn))
        h_new = (1 - z) * n + z * h
        diff = np.linalg.norm(h_new - h)
        h = h_new
        if diff < 1e-12:
            break
    
    r_fp = sigmoid(b_ir + W_hr @ h + b_hr)
    z_fp = sigmoid(b_iz + W_hz @ h + b_hz)
    n_fp = tanh(b_in + r_fp * (W_hn @ h + b_hn))
    
    # Compute Jacobian dF/dh at (h, x=0)
    eps = 1e-6
    A = np.zeros((H, H))
    x0 = np.zeros(8)
    for j in range(H):
        h_plus = h.copy(); h_plus[j] += eps
        pre_r = W_ir @ x0 + b_ir + W_hr @ h_plus + b_hr
        pre_z = W_iz @ x0 + b_iz + W_hz @ h_plus + b_hz
        r = sigmoid(pre_r)
        z = sigmoid(pre_z)
        pre_n = W_in @ x0 + b_in + r * (W_hn @ h_plus + b_hn)
        n = tanh(pre_n)
        F_plus = (1 - z) * n + z * h_plus
        
        h_minus = h.copy(); h_minus[j] -= eps
        pre_r = W_ir @ x0 + b_ir + W_hr @ h_minus + b_hr
        pre_z = W_iz @ x0 + b_iz + W_hz @ h_minus + b_hz
        r = sigmoid(pre_r)
        z = sigmoid(pre_z)
        pre_n = W_in @ x0 + b_in + r * (W_hn @ h_minus + b_hn)
        n = tanh(pre_n)
        F_minus = (1 - z) * n + z * h_minus
        A[:, j] = (F_plus - F_minus) / (2*eps)
    return A, h, r_fp, z_fp, n_fp

src = np.load('/work/_public.npz')
A_A, h_A, r_A, z_A, n_A = linearize_at_fixed_point(src['A_W_ih'], src['A_W_hh'], src['A_b_ih'], src['A_b_hh'], src['A_V'], src['A_c'])
A_B, h_B, r_B, z_B, n_B = linearize_at_fixed_point(src['B_W_ih'], src['B_W_hh'], src['B_b_ih'], src['B_b_hh'], src['B_V'], src['B_c'])

# Compute eigenvalues and eigenvectors of A_A
eigvals_A, eigvecs_A = np.linalg.eig(A_A)
eigvals_B, eigvecs_B = np.linalg.eig(A_B)

# Sort by magnitude
idx_A = np.argsort(-np.abs(eigvals_A))
idx_B = np.argsort(-np.abs(eigvals_B))
print("A top 20 eigenvalues magnitude:", np.abs(eigvals_A[idx_A[:20]]))
print("B top 20 eigenvalues magnitude:", np.abs(eigvals_B[idx_B[:20]]))

# Check how many eigenvalues have magnitude > 0.99
print(f"A: {np.sum(np.abs(eigvals_A) > 0.99)} eigenvalues with |lambda| > 0.99")
print(f"B: {np.sum(np.abs(eigvals_B) > 0.99)} eigenvalues with |lambda| > 0.99")
# Very slow eigenvalues indicate near-integrators (z near 1). 
# If a dimension has eigenvalue near 1, its state can accumulate. Those are important.

# Check the fixed point gates
print(f"A: mean z = {np.mean(z_A):.4f}, mean r = {np.mean(r_A):.4f}")
print(f"B: mean z = {np.mean(z_B):.4f}, mean r = {np.mean(r_B):.4f}")
