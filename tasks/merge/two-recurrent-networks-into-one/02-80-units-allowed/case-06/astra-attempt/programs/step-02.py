# WHY: Identify constant-gate units and inspect their weight-defined recurrence and couplings.
import numpy as np
S=np.load('/work/sources.npz')
sig=lambda x:(1+np.tanh(x/2))/2
for p in ['A','B']:
    wi,wh,bi,bh,v=[S[p+'_'+n] for n in ['W_ih','W_hh','b_ih','b_hh','V']]
    const=np.all(wi[:128].reshape(2,64,8)==0,axis=(0,2)) & np.all(wh[:128].reshape(2,64,64)==0,axis=(0,2))
    L=np.where(const)[0]; N=np.where(~const)[0]
    print('\n',p,'constant-gate units',L,'nonlinear units',N)
    print('unit, wi_n norm, wh_n norm, bn_ih, bn_hh, reset, update, Vcol norm')
    for i in range(64):
        print(i, *np.round([np.linalg.norm(wi[128+i]),np.linalg.norm(wh[128+i]),bi[128+i],bh[128+i],
                            sig(bi[i]+bh[i]),sig(bi[64+i]+bh[64+i]),np.linalg.norm(v[:,i])],7))
    r=sig(bi[L]+bh[L]); z=sig(bi[64+L]+bh[64+L])
    M=z[:,None]*np.eye(len(L))+(1-z)[:,None]*r[:,None]*wh[np.ix_(128+L,L)]
    D=(1-z)[:,None]*r[:,None]*wh[np.ix_(128+L,N)]
    U=(1-z)[:,None]*wi[128+L]
    d=(1-z)*(bi[128+L]+r*bh[128+L])
    print('linear gates r,z ranges',r.min(),r.max(),z.min(),z.max())
    print('linear bias d range',d.min(),d.max(),'norm',np.linalg.norm(d))
    print('linear M singular values',np.round(np.linalg.svd(M,compute_uv=False),6))
    print('linear M eigvals',np.round(np.linalg.eigvals(M),6))
    print('lin from nonlinear D norm',np.linalg.norm(D),'lin from input U norm',np.linalg.norm(U))
    print('lin to nonlinear gate norms', [np.linalg.norm(wh[np.ix_(64*g+N,L)]) for g in range(3)])
    np.savez('/work/structure_'+p+'.npz',L=L,N=N,r=r,z=z,M=M,D=D,U=U,d=d)
