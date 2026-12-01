# WHY: examine weight-only structure of W1 (row norms, near-parallel rows, rank of the linear system v1_i = w_i^T Sigma w_i) before setting up the equations for Sigma. No network is run.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=220)
W1,b1,m1,v1,g1,be1 = [np.asarray(W[k],dtype=np.float64) for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [np.asarray(W[k],dtype=np.float64) for k in ['W2','b2','m2','v2','g2','be2']]
nr = np.linalg.norm(W1,axis=1)
print('row norms W1', nr)
print('v1 full precision', np.array2string(v1, precision=12, suppress_small=False, floatmode='maxprec'))
Wn = W1/nr[:,None]
cs = Wn@Wn.T
iu = np.triu_indices(48,1)
c = cs[iu]
order = np.argsort(-np.abs(c))[:25]
for o in order:
    print('pair', iu[0][o], iu[1][o], 'cos', repr(c[o]), '1-|cos|', 1-abs(c[o]))
print('hist |cos|', np.histogram(np.abs(c), bins=[0,0.2,0.4,0.6,0.8,0.9,0.99,0.999,1.0000001])[0])
# linear system for Sigma from v1: v1_i = sum_{a<=b} w_ia w_ib (2-delta) Sigma_ab
ia, ib = np.triu_indices(12)
A1 = W1[:,ia]*W1[:,ib]*np.where(ia==ib,1.0,2.0)
sv = np.linalg.svd(A1, compute_uv=False)
print('A1 shape', A1.shape, 'sing values', sv)
# v1 / |w|^2 (variance per unit length along each row direction)
print('v1/|w|^2', v1/nr**2)
print('W2 row norms min/max', np.linalg.norm(W2,axis=1).min(), np.linalg.norm(W2,axis=1).max())
print('W1 first rows'); print(W1[:6])
