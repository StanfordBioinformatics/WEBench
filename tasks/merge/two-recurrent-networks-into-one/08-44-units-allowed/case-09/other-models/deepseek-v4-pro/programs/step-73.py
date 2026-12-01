# WHY: Compute combined balanced truncation for the mega block-diagonal linearized system (A on both A and B), using analytical input covariance.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, block_diag

A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']; A_c = W['A_c']
B_W_ih = W['B_W_ih']; B_W_hh = W['B_W_hh']; B_b_ih = W['B_b_ih']; B_b_hh = W['B_b_hh']; B_V = W['B_V']; B_c = W['B_c']

def sigmoid(x): return 1/(1+np.exp(-x))

def find_fp(W_ih, W_hh, b_ih, b_hh):
    H=W_hh.shape[1]; h=np.zeros(H); x=np.zeros(8)
    for _ in range(20000):
        r=sigmoid(W_ih[:H]@x + b_ih[:H] + W_hh[:H]@h + b_hh[:H])
        z=sigmoid(W_ih[H:2*H]@x + b_ih[H:2*H] + W_hh[H:2*H]@h + b_hh[H:2*H])
        n=np.tanh(W_ih[2*H:]@x + b_ih[2*H:] + r*(W_hh[2*H:]@h + b_hh[2*H:]))
        h_new=(1-z)*n + z*h
        if np.linalg.norm(h_new-h)<1e-14: break
        h=h_new
    return h

def linearize(W_ih, W_hh, b_ih, b_hh, hstar):
    H=W_hh.shape[1]; x=np.zeros(8)
    r=sigmoid(W_ih[:H]@x + b_ih[:H] + W_hh[:H]@hstar + b_hh[:H])
    z=sigmoid(W_ih[H:2*H]@x + b_ih[H:2*H] + W_hh[H:2*H]@hstar + b_hh[H:2*H])
    u=W_ih[2*H:]@x + b_ih[2*H:] + r*(W_hh[2*H:]@hstar + b_hh[2*H:])
    n=np.tanh(u)
    dr=r*(1-r); dz=z*(1-z); dn=1-n**2
    W_ir=W_ih[:H]; W_iz=W_ih[H:2*H]; W_in=W_ih[2*H:]
    W_hr=W_hh[:H]; W_hz=W_hh[H:2*H]; W_hn=W_hh[2*H:]; b_hn=b_hh[2*H:]
    dr_dh=dr[:,None]*W_hr; dz_dh=dz[:,None]*W_hz
    du_dh=r[:,None]*W_hn + (W_hn@hstar + b_hn)[:,None]*dr_dh
    dn_dh=dn[:,None]*du_dh
    A = -n[:,None]*dz_dh + (1-z)[:,None]*dn_dh + np.diag(z)
    dr_dx=dr[:,None]*W_ir; dz_dx=dz[:,None]*W_iz
    du_dx=W_in + (W_hn@hstar + b_hn)[:,None]*dr_dx
    dn_dx=dn[:,None]*du_dx
    B = -n[:,None]*dz_dx + (1-z)[:,None]*dn_dx
    return A, B

hA = find_fp(A_W_ih, A_W_hh, A_b_ih, A_b_hh)
hB = find_fp(B_W_ih, B_W_hh, B_b_ih, B_b_hh)
AA, BA = linearize(A_W_ih, A_W_hh, A_b_ih, A_b_hh, hA)
AB, BB = linearize(B_W_ih, B_W_hh, B_b_ih, B_b_hh, hB)

# Combined system
A_comb = np.block([[AA, np.zeros((64,64))], [np.zeros((64,64)), AB]])  # (128,128)
B_comb = np.vstack([BA, BB])  # (128,8)
C_comb = np.block([[A_V, np.zeros((4,64))], [np.zeros((4,64)), B_V]])  # (8,128)

# Input covariance (analytical)
Sigma_x = np.diag([0.33854167]*3 + [0.14973958]*3 + [0.04677083, 0.03507812])
Sigma_x[6,7]=0.01169271; Sigma_x[7,6]=0.01169271

# Gramians
P_comb = solve_discrete_lyapunov(A_comb, B_comb @ Sigma_x @ B_comb.T)
Q_comb = solve_discrete_lyapunov(A_comb.T, C_comb.T @ C_comb)

# Make symmetric
P_comb = (P_comb + P_comb.T)/2
Q_comb = (Q_comb + Q_comb.T)/2

# Hankel singular values
vals_P, vecs_P = np.linalg.eigh(P_comb)
vals_P = np.maximum(vals_P, 0)
sqrt_P = vecs_P @ np.diag(np.sqrt(vals_P)) @ vecs_P.T
M = sqrt_P @ Q_comb @ sqrt_P
vals, U = np.linalg.eigh(M)
idx = np.argsort(vals)[::-1]
hsv = np.sqrt(np.maximum(vals[idx], 0))
print("Combined Hankel singular values (top 30):", hsv[:30])
cum = np.cumsum(hsv)/np.sum(hsv)
for th in [0.9, 0.95, 0.99, 0.999]:
    d = np.searchsorted(cum, th)+1
    print(f"Dim for {th}: {d}")
