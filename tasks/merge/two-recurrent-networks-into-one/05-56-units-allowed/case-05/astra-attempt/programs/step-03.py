# WHY: Derive linearized constant-gate subsystem matrices and analyze their spectra;
# all calculations use weights, not network executions or behavioral data.
import numpy as np
import scipy.linalg as la
D=np.load('/work/sources.npz')
out={}
np.set_printoptions(precision=7,suppress=True,linewidth=180)
for p in ['A','B']:
    I=D[p+'_W_ih'].reshape(3,64,8); R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    L=np.flatnonzero(np.all(I[:2]==0,axis=(0,2)) & np.all(R[:2]==0,axis=(0,2)))
    N=np.setdiff1d(np.arange(64),L)
    r=(1+np.tanh((bi[0,L]+bh[0,L])/2))/2
    z=(1+np.tanh((bi[1,L]+bh[1,L])/2))/2
    M=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(L,L)]
    B=(1-z)[:,None]*I[2,L]
    d=(1-z)*(bi[2,L]+r*bh[2,L])
    C=np.concatenate([R[:,N,:][:,:,L].reshape(-1,len(L)),D[p+'_V'][:,L]],axis=0)
    print('\n',p,'L',L,'N',N)
    print('coupling N -> L',np.linalg.norm(R[2][np.ix_(L,N)]))
    print('r, z ranges',r.min(),r.max(),z.min(),z.max())
    print('M norm',la.norm(M,2),'B norm',la.norm(B,2),'d norm',la.norm(d))
    print('eig M',np.sort_complex(la.eigvals(M)))
    print('sv M',la.svdvals(M))
    ctr=np.concatenate([np.linalg.matrix_power(M,k)@np.column_stack([B,d]) for k in range(len(L))],axis=1)
    print('sv controllability',la.svdvals(ctr))
    obs=np.concatenate([C@np.linalg.matrix_power(M,k) for k in range(len(L))],axis=0)
    print('sv observability',la.svdvals(obs))
    for k,v in dict(L=L,N=N,r=r,z=z,M=M,B=B,d=d,C=C).items():out[p+'_'+k]=v
np.savez('/work/linear_parts.npz',**out)
