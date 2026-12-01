# WHY: weights + input-law analysis (no network run): analytic input autocovariance, stationary covariance of the 16-state filter, and predicted per-readout relative error of 14-state balanced truncations
import numpy as np, scipy.linalg as sl
np.set_printoptions(precision=4, suppress=True, linewidth=250)
J = np.load('/work/joint16.npz'); F, G, C = J['Fr'], J['Gr'], J['Cr']
Gx = G[:, :8]; g0 = G[:, 8]
S = {p: dict(np.load('/work/lin_'+p+'.npz')) for p in 'AB'}
nNA = len(S['A']['N']); nNB = len(S['B']['N'])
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
groups = input_groups()
print('input variances (analytic):', [groups[0][0][0, 0], groups[1][0][3, 3], groups[2][0][6, 6]*groups[2][1][0], groups[2][0][7, 7]*groups[2][1][0]])
def colored_cov(F, G, groups):
    n = F.shape[0]; Sig = np.zeros((n, n))
    for E, rho in groups:
        Lg = sl.solve_discrete_lyapunov(F, G@E@G.T); Sig += rho[0]*Lg; Fk = np.eye(n)
        for k in range(1, len(rho)):
            Fk = Fk@F
            if rho[k] != 0:
                T = Fk@Lg; Sig += rho[k]*(T+T.T)
    return Sig
Sig = colored_cov(F, Gx, groups)
sigvar = np.einsum('ij,jk,ik->i', C, Sig, C)
rA_P = slice(0, 3*nNA); rA_V = slice(3*nNA, 3*nNA+4); rB_P = slice(3*nNA+4, 3*nNA+4+3*nNB); rB_V = slice(3*nNA+4+3*nNB, 3*nNA+8+3*nNB)
print('analytic stationary std of linear outputs A_V', np.sqrt(sigvar[rA_V]), 'B_V', np.sqrt(sigvar[rB_V]))
print('analytic std of gate readouts A (r,z,n)'); print(np.sqrt(sigvar[rA_P]).reshape(3, nNA))
print('analytic std of gate readouts B (r,z,n)'); print(np.sqrt(sigvar[rB_P]).reshape(3, nNB))
def psd_sqrt(M):
    w, U = np.linalg.eigh((M+M.T)/2); w = np.clip(w, 0, None); return U*np.sqrt(w)
def bt(F, G, C, Pc, Qo, k):
    Sc = psd_sqrt(Pc); Ro = psd_sqrt(Qo).T
    U, sv, Vt = np.linalg.svd(Ro@Sc)
    T = Sc@Vt[:k].T/np.sqrt(sv[:k]); Ti = (U[:, :k]/np.sqrt(sv[:k])).T@Ro
    return Ti, T, sv
def err_rows(Fr, Gr, Cr):
    Fe = sl.block_diag(F, Fr); Ge = np.vstack([Gx, Gr]); Ce = np.hstack([C, -Cr])
    Se = colored_cov(Fe, Ge, groups)
    return np.einsum('ij,jk,ik->i', Ce, Se, Ce)
def report(name, Fr, Gr, Cr):
    ev = err_rows(Fr, Gr, Cr); rel = np.sqrt(ev/sigvar)
    print('---', name, ' max|eig|', np.abs(np.linalg.eigvals(Fr)).max())
    print('  rel err A_V', rel[rA_V], 'B_V', rel[rB_V])
    print('  abs err std gates A: max %.4f mean %.4f | B: max %.4f mean %.4f' % (np.sqrt(ev[rA_P]).max(), np.sqrt(ev[rA_P]).mean(), np.sqrt(ev[rB_P]).max(), np.sqrt(ev[rB_P]).mean()))
    print('  rel err gates A: max %.4f median %.4f | B: max %.4f median %.4f' % (rel[rA_P].max(), np.median(rel[rA_P]), rel[rB_P].max(), np.median(rel[rB_P])))
    print('  total err var: gates A %.5f gates B %.5f, A_V %.6f B_V %.6f' % (ev[rA_P].sum(), ev[rB_P].sum(), ev[rA_V].sum(), ev[rB_V].sum()))
Qo = sl.solve_discrete_lyapunov(F.T, C.T@C)
Pw = sl.solve_discrete_lyapunov(F, Gx@Gx.T)
for k in (15, 14, 13):
    Ti, T, sv = bt(F, Gx, C, Pw, Qo, k)
    report('plain BT k=%d' % k, Ti@F@T, Ti@Gx, C@T)
    Ti, T, sv2 = bt(F, Gx, C, Sig, Qo, k)
    report('input-law-weighted BT k=%d' % k, Ti@F@T, Ti@Gx, C@T)
print('plain HSV', sv); print('input-weighted HSV', sv2)
np.savez('/work/stats16.npz', Sig=Sig, sigvar=sigvar)
