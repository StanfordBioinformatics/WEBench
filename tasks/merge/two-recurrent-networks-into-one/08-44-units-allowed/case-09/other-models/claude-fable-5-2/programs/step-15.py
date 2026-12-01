# WHY: build the 44-unit merged candidate: 16+14 gated units copied, shared filter reduced 16->14 by input-law-weighted balanced truncation (weights + input law only); print analytic error predictions
import numpy as np, scipy.linalg as sl, sys
sys.path.insert(0, '/work')
import builder as B
np.set_printoptions(precision=4, suppress=True, linewidth=250)
J = np.load('/work/joint16.npz'); F, G, C = J['Fr'], J['Gr'], J['Cr']
Gx = G[:, :8]; g0 = G[:, 8]; n = 16
S = {p: dict(np.load('/work/lin_'+p+'.npz')) for p in 'AB'}
nNA = len(S['A']['N']); nNB = len(S['B']['N'])
rA_P = slice(0, 3*nNA); rA_V = slice(3*nNA, 3*nNA+4); rB_P = slice(3*nNA+4, 3*nNA+4+3*nNB); rB_V = slice(3*nNA+4+3*nNB, 3*nNA+8+3*nNB)
groups = B.input_groups()
sstar = np.linalg.solve(np.eye(n)-F, g0)
Sig = B.colored_cov(F, Gx, groups)
Lst = sl.solve_discrete_lyapunov(F, np.outer(sstar, sstar))
sigvar = np.einsum('ij,jk,ik->i', C, Sig, C)
def reduce(k, Wrow, Tlen=256.0):
    P = Sig + Lst/Tlen
    Q = sl.solve_discrete_lyapunov(F.T, C.T@(Wrow[:, None]*C))
    Ti, T, sv = B.bt(P, Q, k)
    Fr = Ti@F@T; Grx = Ti@Gx; Cr = C@T
    Fe = sl.block_diag(F, Fr); Ce = np.hstack([C, -Cr])
    Qe = sl.solve_discrete_lyapunov(Fe.T, Ce.T@(Wrow[:, None]*Ce))
    qstar = -np.linalg.solve(Qe[n:, n:], Qe[n:, :n]@sstar)
    gr = (np.eye(k)-Fr)@qstar; d = C@sstar - Cr@qstar
    return dict(Fr=Fr, Grx=Grx, Cr=Cr, gr=gr, d=d, qstar=qstar, sv=sv, Ti=Ti, T=T)
def predict(R, name):
    Fr, Grx, Cr, qstar = R['Fr'], R['Grx'], R['Cr'], R['qstar']
    Fe = sl.block_diag(F, Fr); Ge = np.vstack([Gx, Grx]); Ce = np.hstack([C, -Cr])
    Se = B.colored_cov(Fe, Ge, groups)
    ev = np.einsum('ij,jk,ik->i', Ce, Se, Ce)
    v = np.r_[sstar, qstar]
    Lv = sl.solve_discrete_lyapunov(Fe, np.outer(v, v))
    tr = np.einsum('ij,jk,ik->i', Ce, Lv, Ce)/256.0       # transient error energy averaged over 256 steps
    tot = ev+tr
    print('---', name, 'max|eig Fr|', np.abs(np.linalg.eigvals(Fr)).max(), ' |d| max', np.abs(R['d']).max())
    print('  stationary rel err A_V', np.sqrt(ev[rA_V]/sigvar[rA_V]), 'B_V', np.sqrt(ev[rB_V]/sigvar[rB_V]))
    print('  abs err std (stat+transient) A_V', np.sqrt(tot[rA_V]), 'B_V', np.sqrt(tot[rB_V]))
    for nm, rs, nn in (('A', rA_P, nNA), ('B', rB_P, nNB)):
        e = np.sqrt(tot[rs]).reshape(3, nn)
        print('  gates %s abs err std: r max %.4f mean %.4f | z max %.4f mean %.4f | n max %.4f mean %.4f | transient share %.3f' % (nm, e[0].max(), e[0].mean(), e[1].max(), e[1].mean(), e[2].max(), e[2].mean(), tr[rs].sum()/tot[rs].sum()))
    return tot
Wu = np.ones(C.shape[0])
R = reduce(14, Wu); tot = predict(R, 'BT14 uniform row weights')
print('HSV', R['sv'])
net = B.build(W, ['A', 'B'], R['Fr'], R['Grx'], R['gr'], R['Cr'], R['d'])
np.savez('/work/cand14u.npz', **net)
np.savez('/work/red14u.npz', **R)
print({k: (v.shape, float(np.abs(v).max())) for k, v in net.items()})
# also the exact 16-state reference prediction machinery sanity: k=16 should give ~0 error
R16 = reduce(16, Wu); predict(R16, 'k=16 sanity')
R15 = reduce(15, Wu); predict(R15, 'BT15 uniform (for reference)')
