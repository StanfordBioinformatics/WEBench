# WHY: Write the merged-GRU builder (design: shared reduced linear filter realized by constant-gate small-signal units + copied gated units), and build two diagnostic candidates (lossless filter, one gated unit of the other source dropped) to validate the pipeline via EXECUTE.
import numpy as np, scipy.linalg as sla
code = r'''
import numpy as np, scipy.linalg as sla
H = 64
def load_all(W):
    S = np.load('/work/sets.npz'); R = np.load('/work/red.npz')
    return S, R
def statcov(M, N, Rl):
    P = sla.solve_discrete_lyapunov(M, N @ Rl[0] @ N.T)
    Mt = np.eye(M.shape[0])
    for tau in range(1, Rl.shape[0]):
        Mt = M @ Mt
        if np.abs(Rl[tau]).max() == 0: continue
        X = sla.solve_discrete_lyapunov(M, N @ Rl[tau] @ N.T)
        P = P + X @ Mt.T + Mt @ X
    return P
def bt(Pc, Wo, r):
    Lc = np.linalg.cholesky(Pc); Lo = np.linalg.cholesky(Wo)
    Uu, s, Vt = np.linalg.svd(Lo.T @ Lc)
    Tr = Lc @ Vt[:r].T / np.sqrt(s[:r]); Tl = Lo @ Uu[:, :r] / np.sqrt(s[:r])
    return Tl, Tr, s
def assemble(W, Mh, Nh, dh, ChA, ChB, scale, keepA=None, keepB=None, Hm=44, alpha=1e-3):
    """Mh,Nh,dh: reduced filter (state eta_hat); ChA/ChB: readouts of eta_hat for A/B rows ordered [r(NL), z(NL), n(NL), V(4)].
    scale[i]: expected RMS of eta_hat_i (unit i holds alpha*eta_hat_i/scale_i). keepA/keepB: positions (within NL lists) of gated units kept."""
    S = np.load('/work/sets.npz')
    NLA = S['A_NL']; NLB = S['B_NL']
    if keepA is None: keepA = np.arange(len(NLA))
    if keepB is None: keepB = np.arange(len(NLB))
    m = Mh.shape[0]; a_n = len(keepA); b_n = len(keepB)
    assert m + a_n + b_n == Hm, (m, a_n, b_n)
    D = alpha / np.asarray(scale); Dinv = 1.0 / D
    W_ih = np.zeros((3 * Hm, 8)); W_hh = np.zeros((3 * Hm, Hm)); b_ih = np.zeros(3 * Hm); b_hh = np.zeros(3 * Hm); V = np.zeros((8, Hm)); c = np.zeros(8)
    lin = np.arange(m)
    # linear units: r = 1, z = 0 through biases; n-row realizes the scaled filter
    b_ih[lin] = 40.0; b_ih[Hm + lin] = -40.0
    W_ih[2 * Hm + lin] = D[:, None] * Nh
    b_ih[2 * Hm + lin] = D * dh
    W_hh[np.ix_(2 * Hm + lin, lin)] = D[:, None] * Mh * Dinv[None, :]
    for p, NL, keep, Ch, off, orow in [('A', NLA, keepA, ChA, m, 0), ('B', NLB, keepB, ChB, m + a_n, 4)]:
        Wih = np.asarray(W[p + '_W_ih']); Whh = np.asarray(W[p + '_W_hh']); bih = np.asarray(W[p + '_b_ih']); bhh = np.asarray(W[p + '_b_hh']); Vs = np.asarray(W[p + '_V']); cs = np.asarray(W[p + '_c'])
        nNL = len(NL); src = NL[keep]; dst = off + np.arange(len(keep))
        for g in range(3):
            W_ih[g * Hm + dst] = Wih[g * H + src]
            b_ih[g * Hm + dst] = bih[g * H + src]
            b_hh[g * Hm + dst] = bhh[g * H + src]
            W_hh[np.ix_(g * Hm + dst, dst)] = Whh[np.ix_(g * H + src, src)]
            W_hh[np.ix_(g * Hm + dst, lin)] = Ch[g * nNL + np.asarray(keep)] * Dinv[None, :]
        V[orow:orow + 4][:, dst] = Vs[:, src]
        V[orow:orow + 4][:, lin] = Ch[3 * nNL:3 * nNL + 4] * Dinv[None, :]
        c[orow:orow + 4] = cs
    return dict(W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
def save(path, d):
    for k, v in d.items():
        assert np.all(np.isfinite(v)) and np.abs(v).max() <= 1e8, k
    np.savez(path, **{k: np.asarray(v, dtype=np.float64) for k, v in d.items()})
'''
open('/work/build.py', 'w').write(code)
import sys; sys.path.insert(0, '/work')
import build
R = np.load('/work/red.npz'); Mr, Nr, CA, CB = R['Mr'], R['Nr'], R['CA'], R['CB']
Rx = np.load('/work/Rx.npy')
Px = build.statcov(Mr, Nr[:, :8], Rx); mu = np.linalg.solve(np.eye(15) - Mr, Nr[:, 8])
Ptot = Px + np.outer(mu, mu)
C = np.vstack([CA, CB]); Wo = sla.solve_discrete_lyapunov(Mr.T, C.T @ C)
# lossless: balanced coordinates with all 15 states (a pure change of basis)
Tl, Tr, s = build.bt(Ptot, Wo, 15)
print("Tl^T Tr - I:", np.abs(Tl.T @ Tr - np.eye(15)).max(), " cond Tr:", np.linalg.cond(Tr))
Mh = Tl.T @ Mr @ Tr; Nh = Tl.T @ Nr[:, :8]; dh = Tl.T @ Nr[:, 8]
scale = np.sqrt(s)
# diag A-exact: all 16 A gated units, drop last B gated unit; diag B-exact: drop last A gated unit, all 14 B
dA = build.assemble(W, Mh, Nh, dh, CA @ Tr, CB @ Tr, scale, keepA=np.arange(16), keepB=np.arange(13))
dB = build.assemble(W, Mh, Nh, dh, CA @ Tr, CB @ Tr, scale, keepA=np.arange(15), keepB=np.arange(14))
build.save('/work/diagA.npz', dA); build.save('/work/diagB.npz', dB)
for k, v in dA.items(): print(k, v.shape, "absmax %.4g" % np.abs(v).max())
