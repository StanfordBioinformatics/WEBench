# WHY: Compute reachability and shared invariant subspaces from weights alone, to identify an algebraic merge.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov, eig
D=np.load('/work/linear_analysis.npz')
As=[D[p+'_L'] for p in ['A','B']]
Bs=[np.c_[D[p+'_Bx'],D[p+'_d']] for p in ['A','B']]
L=block_diag(*As); G=np.vstack(Bs)
for name,A,B in [('A',As[0],Bs[0]),('B',As[1],Bs[1]),('joint',L,G)]:
    blocks=[]; X=B.copy()
    for k in range(150):
        blocks.append(X); X=A@X
    K=np.concatenate(blocks,axis=1)
    u,s,v=np.linalg.svd(K,full_matrices=False)
    print(name,'reachability singular values:',s)
    P=solve_discrete_lyapunov(A,B@B.T)
    print(name,'gramian eigenvalues:',np.linalg.eigvalsh((P+P.T)/2)[::-1])
    w,T=eig(A)
    coeff=np.linalg.solve(T,B)
    print(name,'eigenvalues and input strength:')
    if name!='joint':
        for i in np.argsort(-np.linalg.norm(coeff,axis=1)):
            print(' ',w[i],np.linalg.norm(coeff[i]))
    np.savez('/work/reach_'+name+'.npz',L=A,G=B,U=u,s=s,P=P)
