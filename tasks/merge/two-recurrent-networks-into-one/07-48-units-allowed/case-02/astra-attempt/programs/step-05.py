# WHY: Find a shared reachable subspace using only the linear operators derived from source weights.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, eigh
L=np.load('/work/linear_operators.npz')
M=block_diag(L['A_M'],L['B_M'])
U=np.vstack([L['A_U'],L['B_U']])
d=np.r_[L['A_d'],L['B_d']]
G=np.column_stack([U,d])
P=solve_discrete_lyapunov(M,G@G.T)
ev,Q=eigh((P+P.T)/2)
order=np.argsort(ev)[::-1]
ev=ev[order];Q=Q[:,order]
np.set_printoptions(precision=12,suppress=False,linewidth=180)
print('joint reachability Gramian spectrum:',ev)
for rank in [14,15,16,17,18,20,24,32,48]:
    S=Q[:,:rank]
    Ar=S.T@M@S
    Br=S.T@G
    print('rank',rank,'input residual',np.linalg.norm(G-S@Br),
          'invariance residual',np.linalg.norm(M@S-S@Ar),
          'spectral radius',max(abs(np.linalg.eigvals(Ar))))
np.savez('/work/shared_subspace.npz',M=M,U=U,d=d,P=P,eigenvalues=ev,Q=Q)
