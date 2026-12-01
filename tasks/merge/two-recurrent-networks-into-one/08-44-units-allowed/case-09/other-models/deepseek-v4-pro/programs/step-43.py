# WHY: Compute controllability gramian for linearized GRU A to find reachable subspace dimension.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

def sigmoid(x):
    return 1/(1+np.exp(-x))

def linearize(W_ih, W_hh, b_ih, b_hh):
    H = W_hh.shape[1]
    h = np.zeros(H)
    x = np.zeros(8)
    for _ in range(5000):
        r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ h + b_hh[:H])
        z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ h + b_hh[H:2*H])
        n = np.tanh(W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ h + b_hh[2*H:]))
        h_new = (1 - z) * n + z * h
        if np.linalg.norm(h_new - h) < 1e-12:
            break
        h = h_new
    hstar = h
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

A_A, B_A, _ = linearize(W['A_W_ih'], W['A_W_hh'], W['A_b_ih'], W['A_b_hh'])
A_B, B_B, _ = linearize(W['B_W_ih'], W['B_W_hh'], W['B_b_ih'], W['B_b_hh'])

# Solve discrete Lyapunov: A P A^T - P + B B^T = 0
try:
    P_A = solve_discrete_lyapunov(A_A, B_A @ B_A.T)
    vals_A = np.linalg.eigvalsh(P_A)
    print("A controllability eigenvalues (top 20):", sorted(vals_A)[-20:][::-1])
    cum_A = np.cumsum(sorted(vals_A)[::-1])/np.sum(vals_A)
    for th in [0.9, 0.95, 0.99, 0.999]:
        d = np.searchsorted(cum_A, th) + 1
        print(f"A: dim for {th}: {d}")
except Exception as e:
    print("Lyapunov A failed:", e)

try:
    P_B = solve_discrete_lyapunov(A_B, B_B @ B_B.T)
    vals_B = np.linalg.eigvalsh(P_B)
    print("B controllability eigenvalues (top 20):", sorted(vals_B)[-20:][::-1])
    cum_B = np.cumsum(sorted(vals_B)[::-1])/np.sum(vals_B)
    for th in [0.9, 0.95, 0.99, 0.999]:
        d = np.searchsorted(cum_B, th) + 1
        print(f"B: dim for {th}: {d}")
except Exception as e:
    print("Lyapunov B failed:", e)
