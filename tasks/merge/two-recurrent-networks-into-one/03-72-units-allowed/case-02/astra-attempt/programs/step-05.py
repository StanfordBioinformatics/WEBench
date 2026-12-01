# WHY: Check stability and interpolation errors of the proposed reduction,
# using weight matrices only.
import numpy as np
from scipy.linalg import eigvals
D=np.load('/work/reduction.npz')
L=D['L']; T=D['T']; sel=D['sel']; Q=D['Q']; P3=D['P3']
Lr=L[sel]@T
ev=eigvals(Lr)
print('reduced eigenvalues',ev[np.argsort(ev.real)])
print('spectral radius',np.max(np.abs(ev)))
print('linear-subspace reconstruction error',np.linalg.norm(T@Q[sel]-Q))
print('selected-row identity error',np.linalg.norm(T[sel]-np.eye(42)))
print('cubic residual weighted trace',np.trace((np.eye(98)-T@np.eye(98)[sel])@P3@(np.eye(98)-T@np.eye(98)[sel]).T))
