# WHY: Analyze constant-gate subblocks and their weight-derived linear state-space equations; no network execution.
import numpy as np
from scipy.linalg import eigvals
S=np.load('/work/sources.npz')
data={}
for p in ['A','B']:
    I=S[p+'_W_ih'].reshape(3,64,8); R=S[p+'_W_hh'].reshape(3,64,64)
    bi=S[p+'_b_ih'].reshape(3,64); bh=S[p+'_b_hh'].reshape(3,64)
    core=np.flatnonzero(np.linalg.norm(I[:2],axis=(0,2))+np.linalg.norm(R[:2],axis=(0,2))>0)
    lin=np.setdiff1d(np.arange(64),core)
    print('\n',p,'core',core,'linear count',len(lin))
    print('lin gate recurrent max',np.max(np.abs(R[:2,lin])))
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    print('r',np.round(r,6),'z',np.round(z,6))
    print('linear candidate bi',np.round(bi[2,lin],6))
    print('linear candidate bh',np.round(bh[2,lin],6))
    d=bi[2,lin]+r*bh[2,lin]
    print('effective candidate bias',d)
    A=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(lin,lin)]
    B=(1-z)[:,None]*I[2,lin]
    C=((1-z)*r)[:,None]*R[2][np.ix_(lin,core)]
    D=(1-z)*d
    O=np.vstack([R[0][np.ix_(core,lin)],R[1][np.ix_(core,lin)],
                 R[2][np.ix_(core,lin)],S[p+'_V'][:,lin]])
    print('block norms LL, LC, CL:',np.linalg.norm(R[2][np.ix_(lin,lin)]),np.linalg.norm(C),np.linalg.norm(O))
    print('spectral radius and eigs',max(abs(eigvals(A))),np.round(eigvals(A),6))
    for name,M in [('lin input',np.c_[B,C,D]),('lin output',O),('A',A)]:
        print(name,'singular values',np.round(np.linalg.svd(M,compute_uv=False),7))
    for key,val in [('core',core),('lin',lin),('r',r),('z',z),('L',A),('Bx',B),('Bu',C),('d',D),('O',O)]:
        data[p+'_'+key]=val
np.savez('/work/linear_analysis.npz',**data)
