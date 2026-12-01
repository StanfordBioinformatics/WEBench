# WHY: Derive constant-gate linear subsystems algebraically and inspect their controllable dimensions and coupling to the nonlinear cores.
import numpy as np
from scipy.linalg import eigvals, solve_discrete_lyapunov
D=np.load('/work/sources.npz')
data={}
for p in ['A','B']:
    wi,wh,bi,bh,v=[D[p+'_'+k] for k in ['W_ih','W_hh','b_ih','b_hh','V']]
    core=np.flatnonzero(np.any(wi[:64]!=0,axis=1)|np.any(wh[:64]!=0,axis=1))
    lin=np.setdiff1d(np.arange(64),core)
    sig=lambda a:(1+np.tanh(a/2))/2
    r=sig(bi[lin]+bh[lin]); z=sig(bi[64+lin]+bh[64+lin])
    nr=wh[np.ix_(128+lin,lin)]
    M=np.diag(z)+((1-z)*r)[:,None]*nr
    U=(1-z)[:,None]*wi[128+lin]
    d=(1-z)*(bi[128+lin]+r*bh[128+lin])
    rows=np.concatenate([core+g*64 for g in range(3)])
    C=np.concatenate([v[:,lin],wh[np.ix_(rows,lin)]],axis=0)
    K=np.concatenate([U,d[:,None]],axis=1)
    P=solve_discrete_lyapunov(M,K@K.T)
    Q=solve_discrete_lyapunov(M.T,C.T@C)
    evals=eigvals(M)
    print('\nSOURCE',p,'core',core.tolist(),'linear count',len(lin))
    print('core-to-linear max',np.abs(wh[np.ix_(128+lin,core)]).max())
    print('r range',r.min(),r.max(),'z range',z.min(),z.max())
    print('M norm',np.linalg.norm(M),'spectral radius',np.max(np.abs(evals)))
    print('eigenvalues',np.round(evals[np.argsort(-np.abs(evals))],8))
    print('K singular',np.linalg.svd(K,compute_uv=False))
    print('P eigenvalues',np.linalg.eigvalsh(P)[::-1])
    pq=eigvals(P@Q)
    print('Hankel singular values',np.sqrt(np.maximum(pq.real,0))[np.argsort(-pq.real)])
    R=K
    for t in range(1,64):
        R=np.concatenate([K, M@R],axis=1)
    print('reachability singular',np.linalg.svd(R,compute_uv=False))
    print('d norm',np.linalg.norm(d),'effective candidate bias range',
          (bi[128+lin]+r*bh[128+lin]).min(),(bi[128+lin]+r*bh[128+lin]).max())
    data.update({p+'_'+k:a for k,a in dict(core=core,lin=lin,r=r,z=z,M=M,U=U,d=d,C=C,K=K,P=P,Q=Q).items()})
np.savez('/work/linear_analysis.npz',**data)
