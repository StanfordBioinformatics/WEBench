# WHY: build second candidate (x): BT using only the input-law covariance (no offset-transient term in the Gramian), same embedding; print its analytic predictions
import numpy as np, scipy.linalg as sl, sys
sys.path.insert(0, '/work')
import builder as B
np.set_printoptions(precision=4, suppress=True, linewidth=250)
J = np.load('/work/joint16.npz'); F, G, C = J['Fr'], J['Gr'], J['Cr']
Gx = G[:, :8]; g0 = G[:, 8]; n = 16
groups = B.input_groups()
sstar = np.linalg.solve(np.eye(n)-F, g0)
Sig = B.colored_cov(F, Gx, groups)
Lst = sl.solve_discrete_lyapunov(F, np.outer(sstar, sstar))
Wrow = np.ones(C.shape[0])
Q = sl.solve_discrete_lyapunov(F.T, C.T@(Wrow[:, None]*C))
k = 14
Ti, T, sv = B.bt(Sig, Q, k)
Fr = Ti@F@T; Grx = Ti@Gx; Cr = C@T
Fe = sl.block_diag(F, Fr); Ce = np.hstack([C, -Cr])
Qe = sl.solve_discrete_lyapunov(Fe.T, Ce.T@(Wrow[:, None]*Ce))
qstar = -np.linalg.solve(Qe[n:, n:], Qe[n:, :n]@sstar)
gr = (np.eye(k)-Fr)@qstar; d = C@sstar - Cr@qstar
Se = B.colored_cov(Fe, np.vstack([Gx, Grx]), groups)
ev = np.einsum('ij,jk,ik->i', Ce, Se, Ce)
v = np.r_[sstar, qstar]; Lv = sl.solve_discrete_lyapunov(Fe, np.outer(v, v)); tr = np.einsum('ij,jk,ik->i', Ce, Lv, Ce)/256.0
v0 = np.r_[sstar, np.zeros(k)]; Lv0 = sl.solve_discrete_lyapunov(Fe, np.outer(v0, v0)); tr0 = np.einsum('ij,jk,ik->i', Ce, Lv0, Ce)/256.0
print('stationary err var sum', ev.sum(), ' transient (optimal q*) sum', tr.sum(), ' transient if unmodelled sum', tr0.sum())
print('per-row abs err std: stationary max %.4f mean %.4f ; transient max %.4f mean %.4f' % (np.sqrt(ev).max(), np.sqrt(ev).mean(), np.sqrt(tr).max(), np.sqrt(tr).mean()))
print('|d| max', np.abs(d).max(), ' |C s*| max', np.abs(C@sstar).max())
net = B.build(W, ['A', 'B'], Fr, Grx, gr, Cr, d)
np.savez('/work/cand14x.npz', **net)
print({k_: (v_.shape, float(np.abs(v_).max())) for k_, v_ in net.items()})
