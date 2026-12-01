# WHY: Derive weight-only linear coefficient matrices for constant-gate units using tanh(u)=u+O(u^3), and inspect invariant subspaces.
import numpy as np
import scipy.linalg as la
D=np.load('/work/sources.npz')
save={}
np.set_printoptions(precision=9,suppress=True,linewidth=180)
for p in ['A','B']:
    I=D[p+'_W_ih'].reshape(3,64,8); R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    L=np.flatnonzero(np.linalg.norm(I[0],axis=1)==0)
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    M=np.diag(z)+(1-z)[:,None]*r[:,None]*R[2][np.ix_(L,L)]
    U=(1-z)[:,None]*I[2,L]
    J=(1-z)[:,None]*r[:,None]*R[2][np.ix_(L,N)]
    b=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.concatenate([R[g][np.ix_(N,L)] for g in range(3)]+[D[p+'_V'][:,L]],axis=0)
    print('\n',p,'N',N,'L length',len(L))
    print('L driven by nonlinear: norm',np.linalg.norm(J),'max',np.max(np.abs(J)),'zeros',np.mean(J==0))
    print('L bias norm',np.linalg.norm(b),'U norm',np.linalg.norm(U),'M norm',np.linalg.norm(M))
    print('M eigenvalues',np.sort_complex(la.eigvals(M)))
    print('M singular values',la.svdvals(M))
    print('U singular values',la.svdvals(U))
    print('C singular values',la.svdvals(C))
    ev,Q=la.eig(M)
    Ui=la.solve(Q,np.column_stack([U,J,b]))
    Co=C@Q
    print('mode: eigenvalue, input coefficient norm, output coefficient norm')
    for k in np.argsort(ev.real):
        print(ev[k], np.linalg.norm(Ui[k]),np.linalg.norm(Co[:,k]))
    for key,v in dict(L=L,N=N,r=r,z=z,M=M,U=U,J=J,b=b,C=C).items():
        save[p+'_'+key]=v
np.savez('/work/linear_structure.npz',**save)
