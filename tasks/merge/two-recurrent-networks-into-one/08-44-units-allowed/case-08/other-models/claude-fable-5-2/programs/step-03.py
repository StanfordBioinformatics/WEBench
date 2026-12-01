# WHY: Build the affine-linear filter matrices (M, N, d) of the constant-gate units from weights only, and compute reachability/observability ranks and Hankel singular values of A, B and the combined system to determine the minimal order.
import numpy as np, scipy.linalg as sla
np.set_printoptions(precision=5, suppress=True, linewidth=220)
H = 64
S = np.load('/work/sets.npz')
def parts(p):
    Wih = np.asarray(W[p + '_W_ih']); Whh = np.asarray(W[p + '_W_hh']); bih = np.asarray(W[p + '_b_ih']); bhh = np.asarray(W[p + '_b_hh']); V = np.asarray(W[p + '_V']); c = np.asarray(W[p + '_c'])
    L = S[p + '_L']; NL = S[p + '_NL']
    Wir, Wiz, Win = Wih[:H], Wih[H:2*H], Wih[2*H:]
    Whr, Whz, Whn = Whh[:H], Whh[H:2*H], Whh[2*H:]
    sig = lambda u: (1 + np.tanh(u / 2)) / 2
    z = sig(bih[H:2*H][L] + bhh[H:2*H][L]); r = sig(bih[:H][L] + bhh[:H][L])
    M = (1 - z)[:, None] * r[:, None] * Whn[np.ix_(L, L)] + np.diag(z)
    N = (1 - z)[:, None] * Win[L]
    d = (1 - z) * (bih[2*H:][L] + r * bhh[2*H:][L])
    Q = np.vstack([Whr[np.ix_(NL, L)], Whz[np.ix_(NL, L)], Whn[np.ix_(NL, L)], V[:, L]])
    return M, N, d, Q
out = {}
for p in ['A', 'B']:
    M, N, d, Q = parts(p)
    ev = np.linalg.eigvals(M)
    print("=====", p, "M shape", M.shape)
    print("eig |.| sorted:", np.round(np.sort(np.abs(ev))[::-1], 4))
    print("eigs:", np.round(ev[np.argsort(-np.abs(ev))], 4))
    Nd = np.column_stack([N, d])
    # Krylov / controllability
    K = [Nd]
    for k in range(60):
        K.append(M @ K[-1])
    Kc = np.column_stack(K)
    print("sv controllability [N d] (top 30):", np.linalg.svd(Kc, compute_uv=False)[:30])
    Kx = np.column_stack([np.linalg.matrix_power(M, k) @ N for k in range(60)])
    print("sv controllability N only (top 30):", np.linalg.svd(Kx, compute_uv=False)[:30])
    O = np.vstack([Q @ np.linalg.matrix_power(M, k) for k in range(60)])
    print("sv observability (smallest 10):", np.linalg.svd(O, compute_uv=False)[-10:])
    out[p] = (M, N, d, Q)
MA, NA, dA, QA = out['A']; MB, NB, dB, QB = out['B']
Mc = sla.block_diag(MA, MB); Nc = np.vstack([np.column_stack([NA, dA]), np.column_stack([NB, dB])])
K = [Nc]
for k in range(120):
    K.append(Mc @ K[-1])
Kc = np.column_stack(K)
print("===== combined")
print("sv controllability combined [N d] (top 40):", np.linalg.svd(Kc, compute_uv=False)[:40])
np.savez('/work/lin.npz', MA=MA, NA=NA, dA=dA, QA=QA, MB=MB, NB=NB, dB=dB, QB=QB)
