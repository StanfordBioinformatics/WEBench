# WHY: Analyze eigenvalues of linearized dynamics for A and B to determine number of slow modes, then build reduced GRUs using the corresponding eigenvectors.
import numpy as np
from scipy.linalg import schur, eig

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

def linearize(W_ih, W_hh, b_ih, b_hh):
    H = 64
    W_ir = W_ih[:H]; W_iz = W_ih[H:2*H]; W_in = W_ih[2*H:]
    W_hr = W_hh[:H]; W_hz = W_hh[H:2*H]; W_hn = W_hh[2*H:]
    b_ir = b_ih[:H]; b_iz = b_ih[H:2*H]; b_in = b_ih[2*H:]
    b_hr = b_hh[:H]; b_hz = b_hh[H:2*H]; b_hn = b_hh[2*H:]
    # Fixed point
    h = np.zeros(H)
    for i in range(10000):
        r = sigmoid(b_ir + W_hr @ h + b_hr)
        z = sigmoid(b_iz + W_hz @ h + b_hz)
        n = tanh(b_in + r * (W_hn @ h + b_hn))
        h_new = (1 - z) * n + z * h
        if np.max(np.abs(h_new - h)) < 1e-12:
            break
        h = h_new
    # Jacobian at fixed point (x=0)
    eps = 1e-6
    A = np.zeros((H, H))
    x0 = np.zeros(8)
    for j in range(H):
        hp = h.copy(); hp[j] += eps
        r_p = sigmoid(b_ir + W_ir @ x0 + W_hr @ hp + b_hr)
        z_p = sigmoid(b_iz + W_iz @ x0 + W_hz @ hp + b_hz)
        n_p = tanh(b_in + W_in @ x0 + r_p * (W_hn @ hp + b_hn))
        Fp = (1 - z_p) * n_p + z_p * hp
        hm = h.copy(); hm[j] -= eps
        r_m = sigmoid(b_ir + W_ir @ x0 + W_hr @ hm + b_hr)
        z_m = sigmoid(b_iz + W_iz @ x0 + W_hz @ hm + b_hz)
        n_m = tanh(b_in + W_in @ x0 + r_m * (W_hn @ hm + b_hn))
        Fm = (1 - z_m) * n_m + z_m * hm
        A[:, j] = (Fp - Fm) / (2*eps)
    return A, h

src = np.load('/work/_public.npz')
A_A, h_A_fp = linearize(src['A_W_ih'], src['A_W_hh'], src['A_b_ih'], src['A_b_hh'])
A_B, h_B_fp = linearize(src['B_W_ih'], src['B_W_hh'], src['B_b_ih'], src['B_b_hh'])

# Compute eigenvalues and sort by magnitude
eig_A = np.linalg.eigvals(A_A)
eig_B = np.linalg.eigvals(A_B)
mag_A = np.abs(eig_A)
mag_B = np.abs(eig_B)
idx_A = np.argsort(-mag_A)
idx_B = np.argsort(-mag_B)

print("A eigenvalues magnitude (top 30):")
for i in range(30):
    print(f"  {i+1}: |lambda|={mag_A[idx_A[i]]:.6f}, lambda={eig_A[idx_A[i]]:.6f}")

print("\nB eigenvalues magnitude (top 30):")
for i in range(30):
    print(f"  {i+1}: |lambda|={mag_B[idx_B[i]]:.6f}, lambda={eig_B[idx_B[i]]:.6f}")

# Count how many have magnitude > 0.9, > 0.5, etc.
for name, mag in [('A', mag_A), ('B', mag_B)]:
    for thresh in [0.99, 0.95, 0.9, 0.8, 0.5, 0.1]:
        print(f"{name}: {np.sum(mag > thresh)} eigenvalues with |lambda| > {thresh}")
