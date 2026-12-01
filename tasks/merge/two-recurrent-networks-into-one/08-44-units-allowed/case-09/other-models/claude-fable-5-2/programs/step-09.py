# WHY: write a reusable builder (design: copy gated units verbatim; realize the reduced linear filter with small-signal units r=1, z=0; fold DC corrections into biases) and build exact 16-state single-source test candidates
import numpy as np, textwrap
code = r'''
import numpy as np, scipy.linalg as sl
def input_groups(K=47):
    sig_c = (129**2-1)/(12*64**2); Ls = np.arange(8, 49)
    rho_c = np.array([np.clip(Ls-k, 0, None).mean()/Ls.mean() for k in range(K+1)])
    E1 = np.zeros((8, 8)); E1[[0, 1, 2], [0, 1, 2]] = sig_c
    ks = np.arange(16, 65); var_w = (ks*(ks+1)).mean()/(3*64**2)
    E2 = np.zeros((8, 8)); E2[[3, 4, 5], [3, 4, 5]] = var_w
    rho_w = np.zeros(K+1); rho_w[0] = 1
    kk = np.arange(32, 65); Ea2 = (kk**2).mean()/64**2
    E3 = np.zeros((8, 8)); E3[6, 6] = Ea2; E3[7, 7] = 0.75*Ea2; E3[6, 7] = E3[7, 6] = 0.25*Ea2
    rho_p = np.zeros(K+1); rho_p[0] = 2/25; rho_p[1] = 1/25; rho_p[2] = 1/75
    return [(E1, rho_c), (E2, rho_w), (E3, rho_p)]
def colored_cov(F, G, groups):
    n = F.shape[0]; Sig = np.zeros((n, n))
    for E, rho in groups:
        Lg = sl.solve_discrete_lyapunov(F, G@E@G.T); Sig += rho[0]*Lg; Fk = np.eye(n)
        for k in range(1, len(rho)):
            Fk = Fk@F
            if rho[k] != 0:
                T = Fk@Lg; Sig += rho[k]*(T+T.T)
    return Sig
def psd_sqrt(M):
    w, U = np.linalg.eigh((M+M.T)/2); w = np.clip(w, 0, None); return U*np.sqrt(w)
def bt(Pc, Qo, k):
    Sc = psd_sqrt(Pc); Ro = psd_sqrt(Qo).T
    U, sv, Vt = np.linalg.svd(Ro@Sc)
    T = Sc@Vt[:k].T/np.sqrt(sv[:k]); Ti = (U[:, :k]/np.sqrt(sv[:k])).T@Ro
    return Ti, T, sv
def build(W, parts, Fr, Grx, gr, Cr, d, sigma_h=1e-3, Hn=44):
    """Cr, d rows: [P_A (3*nA: r,z,n); V_A (4); P_B (3*nB); V_B (4)] in the coordinates of the reduced state q.
    Linear units carry h = M q (M whitens q's stationary covariance under the input law, scaled to sigma_h)."""
    S = {p: dict(np.load('/work/lin_'+p+'.npz')) for p in 'AB'}
    nN = {p: len(S[p]['N']) for p in 'AB'}
    rows = {'A': 0, 'B': 3*nN['A']+4}
    k = Fr.shape[0]
    Sigq = colored_cov(Fr, Grx, input_groups())
    w, U = np.linalg.eigh(Sigq); M = sigma_h*(U/np.sqrt(w))@U.T; Minv = np.linalg.inv(M)
    Fh = M@Fr@Minv; Gh = M@Grx; gh = M@gr; Ch = Cr@Minv
    W_ih = np.zeros((3*Hn, 8)); W_hh = np.zeros((3*Hn, Hn)); b_ih = np.zeros(3*Hn); b_hh = np.zeros(3*Hn); V = np.zeros((8, Hn)); c = np.zeros(8)
    pos = 0; offs = {}
    for p in parts:
        offs[p] = pos; pos += nN[p]
    Lidx = np.arange(pos, pos+k); assert pos+k <= Hn
    for p in parts:
        N = S[p]['N']; n = nN[p]; idx = np.arange(offs[p], offs[p]+n); r0 = rows[p]
        for g in range(3):
            W_ih[g*Hn+idx] = W[p+'_W_ih'][g*64+N]
            W_hh[np.ix_(g*Hn+idx, idx)] = W[p+'_W_hh'][g*64:(g+1)*64][np.ix_(N, N)]
            W_hh[np.ix_(g*Hn+idx, Lidx)] = Ch[r0+g*n:r0+(g+1)*n]
            b_ih[g*Hn+idx] = W[p+'_b_ih'][g*64+N]
            b_hh[g*Hn+idx] = W[p+'_b_hh'][g*64+N] + d[r0+g*n:r0+(g+1)*n]
        o = 0 if p == 'A' else 4
        V[o:o+4, idx] = W[p+'_V'][:, N]; V[o:o+4, Lidx] = Ch[r0+3*n:r0+3*n+4]; c[o:o+4] = W[p+'_c'] + d[r0+3*n:r0+3*n+4]
    b_ih[0*Hn+Lidx] = 40.0     # reset gate = 1
    b_ih[1*Hn+Lidx] = -40.0    # update gate = 0  ->  h_t = n_t
    W_ih[2*Hn+Lidx] = Gh
    W_hh[np.ix_(2*Hn+Lidx, Lidx)] = Fh
    b_ih[2*Hn+Lidx] = gh
    return dict(W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
'''
open('/work/builder.py', 'w').write(code)
import sys; sys.path.insert(0, '/work')
import builder as B
J = np.load('/work/joint16.npz'); F, G, C = J['Fr'], J['Gr'], J['Cr']
for p in 'AB':
    net = B.build(W, [p], F, G[:, :8], G[:, 8], C, np.zeros(C.shape[0]))
    np.savez('/work/cand'+p+'16.npz', **net)
    print(p, {k: (v.shape, float(np.abs(v).max())) for k, v in net.items()})
