# WHY: Derive constant-gate linear approximations and inspect their spectra and weight-based controllability/observability.
import numpy as np
from scipy.linalg import eigvals, solve_discrete_lyapunov, block_diag
np.set_printoptions(precision=7,suppress=True,linewidth=140)
for p in ['A','B']:
    d=dict(np.load('/work/source_'+p+'.npz'))
    wi=d['W_ih'].reshape(3,64,8); wh=d['W_hh'].reshape(3,64,64)
    bi=d['b_ih'].reshape(3,64); bh=d['b_hh'].reshape(3,64)
    lin=np.where((np.linalg.norm(wi[:2],axis=(0,2))==0)&(np.linalg.norm(wh[:2],axis=(0,2))==0))[0]
    non=np.setdiff1d(np.arange(64),lin)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    K=wh[2][np.ix_(lin,lin)]
    F=np.diag(z)+(1-z)[:,None]*r[:,None]*K
    G=(1-z)[:,None]*wi[2,lin]
    b=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.vstack([wh[:,non][:,:,lin].reshape(-1,len(lin)),d['V'][:,lin]])
    ev=np.sort_complex(eigvals(F))
    print('\nSOURCE',p,'linear',len(lin),'nonlinear',len(non),'nonlinear->linear max',np.abs(wh[2][np.ix_(lin,non)]).max())
    print('r/z ranges',r.min(),r.max(),z.min(),z.max())
    print('F singular values',np.linalg.svd(F,compute_uv=False))
    print('F eigenvalues',ev)
    print('G singular values',np.linalg.svd(G,compute_uv=False),'b norm/max',np.linalg.norm(b),np.max(np.abs(b)))
    print('C singular values',np.linalg.svd(C,compute_uv=False))
    Gin=np.column_stack([G,b])
    P=solve_discrete_lyapunov(F,Gin@Gin.T)
    Q=solve_discrete_lyapunov(F.T,C.T@C)
    pe,pu=np.linalg.eigh(P)
    R=pu*np.sqrt(np.maximum(pe,0))
    hsv=np.sqrt(np.maximum(np.linalg.eigvalsh(R.T@Q@R),0))[::-1]
    print('Gramian P eigenvalues',pe[::-1])
    print('Hankel sv',hsv)
    np.savez('/work/linear_'+p+'.npz',lin=lin,non=non,r=r,z=z,F=F,G=G,b=b,C=C,P=P,Q=Q,hsv=hsv)
