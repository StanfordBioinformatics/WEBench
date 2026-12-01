# WHY: Analyze controllability and observability from weights alone, without input trajectories.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, eigh
S=np.load('/work/structure.npz')
np.set_printoptions(precision=8,suppress=True,linewidth=180)
A=block_diag(S['A_D'],S['B_D'])
B=np.vstack([np.column_stack([S[p+'_U'],S[p+'_d']]) for p in ['A','B']])
C=block_diag(S['A_C'],S['B_C'])
for name,a,b,c in [('A',S['A_D'],B[:49],S['A_C']),('B',S['B_D'],B[49:],S['B_C']),('joint',A,B,C)]:
    P=solve_discrete_lyapunov(a,b@b.T)
    Q=solve_discrete_lyapunov(a.T,c.T@c)
    ep,up=eigh((P+P.T)/2)
    L=up*np.sqrt(np.maximum(ep,0))
    sig=np.sqrt(np.maximum(eigh(L.T@Q@L,eigvals_only=True),0))[::-1]
    print('\n',name)
    print('sqrt controllability eigenvalues',np.sqrt(np.maximum(ep[::-1],0)))
    print('Hankel singular values',sig)
    print('Gramian residual',np.linalg.norm(P-a@P@a.T-b@b.T)/np.linalg.norm(P))
np.savez('/work/joint_linear.npz',A=A,B=B,C=C)
