# WHY: Compute weight-only Gramians and Hankel singular values for a joint linear approximation.
import numpy as np
import scipy.linalg as la
S=np.load('/work/sources.npz'); P=np.load('/work/parts.npz')
L=la.block_diag(P['A_L'],P['B_L'])
U=np.vstack([np.column_stack([P[p+'_U'],P[p+'_d']]) for p in ['A','B']])
obs=[]
for p in ['A','B']:
    lin=P[p+'_lin']; non=P[p+'_non']
    wh=S[p+'_W_hh'].reshape(3,64,64)
    o=np.vstack([wh[g][np.ix_(non,lin)] for g in range(3)]+[S[p+'_V'][:,lin]])
    obs.append(o)
O=la.block_diag(*obs)
C=la.solve_discrete_lyapunov(L,U@U.T)
Q=la.solve_discrete_lyapunov(L.T,O.T@O)
C=(C+C.T)/2; Q=(Q+Q.T)/2
ec,vc=la.eigh(C)
sqC=vc*np.sqrt(np.maximum(ec,0))[None,:]
h=la.svdvals(sqC.T@Q@sqC)
print('joint controllability eigenvalues',la.eigvalsh(C)[::-1])
print('joint observability eigenvalues',la.eigvalsh(Q)[::-1])
print('joint Hankel singular values',np.sqrt(np.maximum(h,0)))
for p,o in zip(['A','B'],obs):
    l=P[p+'_L']; u=np.column_stack([P[p+'_U'],P[p+'_d']])
    c=la.solve_discrete_lyapunov(l,u@u.T)
    q=la.solve_discrete_lyapunov(l.T,o.T@o)
    ec,vc=la.eigh(c)
    sc=vc*np.sqrt(np.maximum(ec,0))[None,:]
    print(p,'controllability',la.eigvalsh(c)[::-1])
    print(p,'Hankel',np.sqrt(np.maximum(la.eigvalsh(sc.T@q@sc),0))[::-1])
np.savez('/work/joint.npz',L=L,U=U,O=O,C=C,Q=Q)
