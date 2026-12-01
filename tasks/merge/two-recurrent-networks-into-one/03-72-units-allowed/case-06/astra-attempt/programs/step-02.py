# WHY: Partition units by gate structure and examine the weight-defined linear blocks and their coupling.
import numpy as np
from scipy.special import expit
S=np.load('/work/sources.npz')
out={}
for p in ['A','B']:
    wi=S[p+'_W_ih'].reshape(3,64,8)
    wh=S[p+'_W_hh'].reshape(3,64,64)
    bi=S[p+'_b_ih'].reshape(3,64)
    bh=S[p+'_b_hh'].reshape(3,64)
    lin=np.where((np.linalg.norm(wi[:2],axis=(0,2))+np.linalg.norm(wh[:2],axis=(0,2)))==0)[0]
    non=np.setdiff1d(np.arange(64),lin)
    r=expit(bi[0,lin]+bh[0,lin])
    z=expit(bi[1,lin]+bh[1,lin])
    L=np.diag(z)+(1-z)[:,None]*r[:,None]*wh[2][np.ix_(lin,lin)]
    U=(1-z)[:,None]*wi[2,lin]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    print('\n',p, 'linear',lin,'nonlinear',non)
    print('r',r,'z',z)
    print('candidate bias',bi[2,lin]+r*bh[2,lin])
    for g in range(3):
        print('gate',g,'lin<-non',np.linalg.norm(wh[g][np.ix_(lin,non)]),
              'non<-lin',np.linalg.norm(wh[g][np.ix_(non,lin)]),
              'non<-non',np.linalg.norm(wh[g][np.ix_(non,non)]))
    print('linear eigenvalues',np.linalg.eigvals(L))
    print('L norm',np.linalg.norm(L,2),'U singular',np.linalg.svd(U,compute_uv=False))
    print('d norm',np.linalg.norm(d))
    for k,a in [('lin',lin),('non',non),('r',r),('z',z),('L',L),('U',U),('d',d)]:
        out[p+'_'+k]=a
np.savez('/work/parts.npz',**out)
