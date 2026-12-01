# WHY: Derive constant-gate subsystem matrices directly from weights and inspect their scale and algebraic spectra; no input sequence is evaluated.
import numpy as np
D=np.load('/work/sources.npz')
out={}
for p in ['A','B']:
    wi,wh=D[p+'_W_ih'].reshape(3,64,8),D[p+'_W_hh'].reshape(3,64,64)
    bi,bh=D[p+'_b_ih'].reshape(3,64),D[p+'_b_hh'].reshape(3,64)
    L=np.flatnonzero(np.all(wi[0]==0,axis=1)&np.all(wh[0]==0,axis=1))
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    K=r[:,None]*wh[2][np.ix_(L,L)]
    U=wi[2,L]
    b=bi[2,L]+r*bh[2,L]
    M=np.diag(z)+(1-z)[:,None]*K
    J=(1-z)[:,None]*U
    q=(1-z)*b
    print('\n',p,'L',L,'N',N)
    for name,a in [('r',r),('z',z),('U',U),('b',b),('K',K),('M',M)]:
        print(name,'min/max',a.min(),a.max(),'norm',np.linalg.norm(a))
        if a.ndim==1: print(np.round(a,10))
    print('U singular values',np.linalg.svd(U,compute_uv=False))
    print('M eigenvalues',np.linalg.eigvals(M))
    print('M singular values',np.linalg.svd(M,compute_uv=False))
    print('Candidate input l1 norms',np.round(np.sum(np.abs(U),axis=1),6))
    out.update({p+'_'+k:v for k,v in dict(L=L,N=N,r=r,z=z,K=K,U=U,b=b,M=M,J=J,q=q).items()})
np.savez('/work/linear_blocks.npz',**out)
