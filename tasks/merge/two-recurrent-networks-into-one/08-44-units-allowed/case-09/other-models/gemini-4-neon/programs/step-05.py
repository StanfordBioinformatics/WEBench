# WHY: Inspect S_A and S_B unit-level structure/importance, quantify LTI readout energy vs S readout energy, check joint Hankel singular values of the 16-dim shared L core, and bound tanh nonlinearity in A and B's L blocks.
import numpy as np
from scipy import linalg

def sigmoid(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))

def load_split(prefix):
    W_ih = W[f'{prefix}_W_ih']
    W_hh = W[f'{prefix}_W_hh']
    b_ih = W[f'{prefix}_b_ih']
    b_hh = W[f'{prefix}_b_hh']
    V = W[f'{prefix}_V']
    c = W[f'{prefix}_c']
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
    M_L = np.diag(z_L) + np.diag((1.0 - z_L) * r_L) @ W_hn[np.ix_(L, L)]
    B_L = np.diag(1.0 - z_L) @ W_in[L]
    d_L = (1.0 - z_L) * (b_in[L] + r_L * b_hn[L])
    P = linalg.solve_discrete_lyapunov(M_L, B_L @ B_L.T)
    evals, evecs = np.linalg.eigh(P)
    U = evecs[:, np.argsort(evals)[::-1][:16]]
    return dict(
        S=S, L=L, U=U, r_L=r_L, z_L=z_L,
        M_L=M_L, B_L=B_L, d_L=d_L,
        M=U.T @ M_L @ U, B=U.T @ B_L, d=U.T @ d_L,
        W_ir_S=W_ir[S], W_iz_S=W_iz[S], W_in_S=W_in[S],
        W_hr_SS=W_hr[np.ix_(S, S)], W_hz_SS=W_hz[np.ix_(S, S)], W_hn_SS=W_hn[np.ix_(S, S)],
        W_hr_SL=W_hr[np.ix_(S, L)], W_hz_SL=W_hz[np.ix_(S, L)], W_hn_SL=W_hn[np.ix_(S, L)],
        W_hr_Su=W_hr[np.ix_(S, L)] @ U, W_hz_Su=W_hz[np.ix_(S, L)] @ U, W_hn_Su=W_hn[np.ix_(S, L)] @ U,
        b_r_S=b_ir[S]+b_hr[S], b_z_S=b_iz[S]+b_hz[S], b_in_S=b_in[S], b_hn_S=b_hn[S],
        V_S=V[:, S], V_L=V[:, L], V_u=V[:, L] @ U, c=c,
        W_in_L=W_in[L], W_hn_LL=W_hn[np.ix_(L, L)], b_in_L=b_in[L], b_hn_L=b_hn[L]
    )

A = load_split('A')
B = load_split('B')

# Similarity T from A core to B core
def ctrl_mat(M, Bm, steps=16):
    cols, cur = [], Bm
    for _ in range(steps):
        cols.append(cur)
        cur = M @ cur
    return np.hstack(cols)

T = np.linalg.lstsq(ctrl_mat(A['M'], A['B']).T, ctrl_mat(B['M'], B['B']).T, rcond=None)[0].T

# 1. Check tanh nonlinearity scale in original A and B's L blocks
# Steady-state L2 std of pre-tanh u_L under unit-variance white x_t and constant bias:
# u_L(t) = W_in_L x_t + diag(r_L) W_hn_LL h_L(t-1) + (b_in_L + r_L * b_hn_L)
for name, D in [('A', A), ('B', B)]:
    P_x = linalg.solve_discrete_lyapunov(D['M_L'], D['B_L'] @ D['B_L'].T)
    h_dc = np.linalg.solve(np.eye(len(D['L'])) - D['M_L'], D['d_L'])
    # Covariance of u_L under white N(0, I/3) input (since uniform in [-1,1] has var ~ 1/3)
    A_u = np.diag(D['r_L']) @ D['W_hn_LL']
    cov_u = (1.0/3.0) * (D['W_in_L'] @ D['W_in_L'].T + A_u @ P_x @ A_u.T)
    u_dc = D['b_in_L'] + D['r_L'] * D['b_hn_L'] + A_u @ h_dc
    std_u = np.sqrt(np.diag(cov_u))
    # Also impulse response L1 bound for worst-case |x_t| <= 1:
    # h_L(t) = sum_{k=0}^{t-1} M_L^k (B_L x_{t-k} + d_L)
    cur_B = D['B_L'].copy()
    cur_d = D['d_L'].copy()
    l1_h = np.zeros(len(D['L']))
    l1_u = np.sum(np.abs(D['W_in_L']), axis=1) + np.abs(D['b_in_L'] + D['r_L'] * D['b_hn_L'])
    for k in range(256):
        l1_h += np.sum(np.abs(cur_B), axis=1) + np.abs(cur_d)
        l1_u += np.sum(np.abs(A_u @ cur_B), axis=1) + np.abs(A_u @ cur_d)
        cur_B = D['M_L'] @ cur_B
        cur_d = D['M_L'] @ cur_d
    print(f"\n=== Original {name} L-block nonlinearity scale ===")
    print(f"  max std(u_L) (white var=1/3) = {std_u.max():.5f}, median = {np.median(std_u):.5f}")
    print(f"  max |u_dc| = {np.max(np.abs(u_dc)):.5f}")
    print(f"  worst-case L1 bound max|h_L| <= {l1_h.max():.5f}, max|u_L| <= {l1_u.max():.5f}")
    print(f"  estimated cubic tanh distortion (u^3/3 / u = u^2/3) at rms u: {(std_u.max()**2)/3:.3e}, at worst-case: {(l1_u.max()**2)/3:.3e}")

# 2. Inspect S_A and S_B internal structure
for name, D in [('A', A), ('B', B)]:
    nS = len(D['S'])
    P_u = linalg.solve_discrete_lyapunov(D['M'], D['B'] @ D['B'].T)
    P_half = linalg.sqrtm(P_u).real
    print(f"\n=== Network {name} S-block ({nS} units) detailed profile ===")
    # How big is V_u h_u vs V_S h_S?
    v_u_rms = np.sqrt(np.trace(D['V_u'] @ P_u @ D['V_u'].T) / 3.0)
    v_u_dc = np.linalg.norm(D['V_u'] @ np.linalg.solve(np.eye(16) - D['M'], D['d']))
    print(f"  V_u: rms_out (white var=1/3) = {v_u_rms:.4f}, dc_out = {v_u_dc:.4f}, ||V_S||_F = {np.linalg.norm(D['V_S']):.4f}")
    print("  Per-unit S stats (idx, orig_u, ||V_S[:,i]||, ||W_h_SS[:,i]||, ||W_i_S[i]||, ||W_h_Su[i]*P^1/2||, b_z, b_r, sig(b_z)):")
    for i in range(nS):
        v_n = np.linalg.norm(D['V_S'][:, i])
        rec_out = np.sqrt(np.sum(D['W_hr_SS'][:, i]**2) + np.sum(D['W_hz_SS'][:, i]**2) + np.sum(D['W_hn_SS'][:, i]**2))
        rec_in = np.sqrt(np.sum(D['W_hr_SS'][i, :]**2) + np.sum(D['W_hz_SS'][i, :]**2) + np.sum(D['W_hn_SS'][i, :]**2))
        in_x = np.sqrt(np.sum(D['W_ir_S'][i]**2) + np.sum(D['W_iz_S'][i]**2) + np.sum(D['W_in_S'][i]**2))
        in_u = np.sqrt(np.sum((D['W_hr_Su'][i] @ P_half)**2) + np.sum((D['W_hz_Su'][i] @ P_half)**2) + np.sum((D['W_hn_Su'][i] @ P_half)**2))
        print(f"    [{i:2d}] u={D['S'][i]:2d}: V={v_n:.3f}, SS_out={rec_out:.3f}, SS_in={rec_in:.3f}, in_x={in_x:.3f}, in_u_rms={in_u/np.sqrt(3):.3f}, "
              f"b_z={D['b_z_S'][i]:+.2f} (sig={sigmoid(D['b_z_S'][i]):.2f}), b_r={D['b_r_S'][i]:+.2f}")
    # Check eigenvalues/singular values of W_h_SS blocks
    W_SS_all = np.vstack([D['W_hr_SS'], D['W_hz_SS'], D['W_hn_SS']])
    print(f"  sv(W_h_SS stacked): {np.round(np.linalg.svd(W_SS_all, compute_uv=False), 3)}")
    print(f"  sv(W_hn_SS):        {np.round(np.linalg.svd(D['W_hn_SS'], compute_uv=False), 3)}")
    # Check if any pairs of units in S are similar to each other
    f_rz = np.hstack([D['W_ir_S'], D['W_hr_Su'] @ P_half, D['b_r_S'][:, None],
                      D['W_iz_S'], D['W_hz_Su'] @ P_half, D['b_z_S'][:, None]])
    f_n = np.hstack([D['W_in_S'], D['W_hn_Su'] @ P_half, D['b_in_S'][:, None], D['b_hn_S'][:, None]])
    max_cos = 0.0
    best_pair = None
    for i in range(nS):
        for j in range(i+1, nS):
            for s in [+1, -1]:
                vi = np.concatenate([f_rz[i], f_n[i]])
                vj = np.concatenate([f_rz[j], s*f_n[j]])
                c = np.dot(vi, vj) / (np.linalg.norm(vi) * np.linalg.norm(vj))
                if c > max_cos:
                    max_cos, best_pair = c, (i, j, s)
    print(f"  Max intra-S cosine similarity: {max_cos:.4f} at pair {best_pair}")

# 3. Joint 16-dim LTI core analysis (in A's core coordinates)
M16, B16, d16 = A['M'], A['B'], A['d']
# Readouts of A and B from the 16-dim core:
C_A_V = A['V_u']
C_A_S = np.vstack([A['W_hr_Su'], A['W_hz_Su'], A['W_hn_Su']])
C_B_V = B['V_u'] @ T
C_B_S = np.vstack([B['W_hr_Su'] @ T, B['W_hz_Su'] @ T, B['W_hn_Su'] @ T])
C_A_all = np.vstack([C_A_V, C_A_S])
C_B_all = np.vstack([C_B_V, C_B_S])
C_joint = np.vstack([C_A_all, C_B_all])

P16 = linalg.solve_discrete_lyapunov(M16, B16 @ B16.T)
P16_d = linalg.solve_discrete_lyapunov(M16, B16 @ B16.T + np.outer(d16, d16))

for label, Cmat in [('V_A only (4)', C_A_V), ('S_A gates (48)', C_A_S), ('A all (52)', C_A_all),
                    ('V_B only (4)', C_B_V), ('S_B gates (42)', C_B_S), ('B all (46)', C_B_all),
                    ('V_A+V_B (8)', np.vstack([C_A_V, C_B_V])),
                    ('Joint all (98)', C_joint)]:
    Q = linalg.solve_discrete_lyapunov(M16.T, Cmat.T @ Cmat)
    hsv = np.sort(np.sqrt(np.maximum(0, np.real(np.linalg.eigvals(P16 @ Q)))))[::-1]
    h2_tot = np.sqrt(np.trace(Cmat @ P16 @ Cmat.T))
    print(f"\n  HSV for {label:16s} (H2={h2_tot:.4f}):")
    print("   ", [f"{v:.4f}" for v in hsv])
    print(f"    2*sum(hsv[14:])/hsv[0] = {2*np.sum(hsv[14:])/hsv[0]:.5f}, tail_ratio_14 = {np.sum(hsv[14:])/np.sum(hsv):.5f}")
