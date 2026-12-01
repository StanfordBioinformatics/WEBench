# WHY: Analyze the exact linearized LTI dynamics (M_L, B_L, d_L, C_L), eigenvalues, and Hankel singular values of the autonomous L blocks in A and B.
import numpy as np
from scipy import linalg

def sigmoid(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))

def analyze_L(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    H = 64

    W_ir, W_iz, W_in = W_ih[:H], W_ih[H:2*H], W_ih[2*H:]
    W_hr, W_hz, W_hn = W_hh[:H], W_hh[H:2*H], W_hh[2*H:]
    b_ir, b_iz, b_in = b_ih[:H], b_ih[H:2*H], b_ih[2*H:]
    b_hr, b_hz, b_hn = b_hh[:H], b_hh[H:2*H], b_hh[2*H:]

    tot_out = np.sqrt(np.sum(W_hh**2, axis=0) + np.sum(V**2, axis=0))
    S = np.where(tot_out < 20)[0]
    L = np.where(tot_out >= 20)[0]

    r_L = sigmoid(b_ir[L] + b_hr[L])
    z_L = sigmoid(b_iz[L] + b_hz[L])

    # Linearized: h_L(t) = M_L h_L(t-1) + B_L x_t + d_L
    M_L = np.diag(z_L) + np.diag((1.0 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_L = np.diag(1.0 - z_L) @ W_in[L]
    d_raw = b_in[L] + r_L * b_hn[L]
    d_L = (1.0 - z_L) * d_raw

    C_L = np.vstack([
        V[:, L],
        W_hr[np.ix_(S, L)],
        W_hz[np.ix_(S, L)],
        W_hn[np.ix_(S, L)],
    ])

    print(f"\n=== Network {prefix} L-block (nL={len(L)}, nS={len(S)}) ===")
    print(f"  ||b_in[L] + r_L * b_hn[L]||_2 = {np.linalg.norm(d_raw):.3e}, maxabs = {np.max(np.abs(d_raw)):.3e}")
    print(f"  ||d_L||_2 = {np.linalg.norm(d_L):.3e}, maxabs = {np.max(np.abs(d_L)):.3e}")
    print(f"  ||C_L @ d_L||_2 = {np.linalg.norm(C_L @ d_L):.3e}")
    print(f"  ||C_L @ B_L||_F = {np.linalg.norm(C_L @ B_L):.4f}")

    # Eigenvalues of M_L
    eigvals = np.linalg.eigvals(M_L)
    idx_e = np.argsort(-np.abs(eigvals))
    eigvals = eigvals[idx_e]
    print(f"  Max |eig(M_L)| = {np.max(np.abs(eigvals)):.6f}")
    print(f"  Top 25 |eig(M_L)|: {np.round(np.abs(eigvals[:25]), 5)}")
    print(f"  Top 20 eig(M_L):")
    for k in range(20):
        ev = eigvals[k]
        print(f"    [{k:2d}] {ev.real:+.6f} {ev.imag:+.6f}j  (|.|={abs(ev):.6f})")

    # Compute controllability & observability Gramians via discrete Lyapunov equations
    # P - M P M^T = B B^T (and with d_L included too)
    # Q - M^T Q M = C^T C
    if np.max(np.abs(eigvals)) < 1.0:
        P_x = linalg.solve_discrete_lyapunov(M_L, B_L @ B_L.T)
        B_aug = np.hstack([B_L, d_L[:, None]])
        P_aug = linalg.solve_discrete_lyapunov(M_L, B_aug @ B_aug.T)
        Q = linalg.solve_discrete_lyapunov(M_L.T, C_L.T @ C_L)

        # Hankel singular values = sqrt(eigvals(P @ Q))
        hsv_x = np.sqrt(np.maximum(0.0, np.real(np.linalg.eigvals(P_x @ Q))))
        hsv_x = np.sort(hsv_x)[::-1]
        hsv_aug = np.sqrt(np.maximum(0.0, np.real(np.linalg.eigvals(P_aug @ Q))))
        hsv_aug = np.sort(hsv_aug)[::-1]
        print("  Hankel singular values (B_L only, top 25):")
        print("   ", [f"{v:.4e}" for v in hsv_x[:25]])
        print("  Hankel singular values (B_L + d_L, top 25):")
        print("   ", [f"{v:.4e}" for v in hsv_aug[:25]])

        # Also eigenvalues of P_x and Q separately
        ev_P = np.sort(np.maximum(0, np.linalg.eigvalsh(P_x)))[::-1]
        ev_Q = np.sort(np.maximum(0, np.linalg.eigvalsh(Q)))[::-1]
        print("  sqrt(eig(P_x)) top 25:", [f"{np.sqrt(v):.3e}" for v in ev_P[:25]])
        print("  sqrt(eig(Q))   top 25:", [f"{np.sqrt(v):.3e}" for v in ev_Q[:25]])
    else:
        print("  M_L is NOT Schur stable! Checking Hankel matrix over finite horizon.")

    return S, L, M_L, B_L, d_L, C_L, eigvals

resA = analyze_L('A')
resB = analyze_L('B')

# Compare top eigenvalues of A and B
print("\n=== Comparing eigenvalues of M_L(A) and M_L(B) ===")
evA, evB = resA[6], resB[6]
for i in range(20):
    dists = np.abs(evB - evA[i])
    j = np.argmin(dists)
    print(f"  A[{i:2d}]={evA[i].real:+.6f}{evA[i].imag:+.6f}j  <-->  B[{j:2d}]={evB[j].real:+.6f}{evB[j].imag:+.6f}j  (dist={dists[j]:.3e})")
