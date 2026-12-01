# WHY: Derive constant-gate linear subsystem matrices and inspect their algebraic spectra, without evaluating any input sequence.
import numpy as np
from scipy.linalg import eigvals, svdvals, solve_discrete_lyapunov
D=np.load('/work/sources.npz'); out={}
np.set_printoptions(precision=7,suppress=True,linewidth=180)
for p in ['A','B']:
    I=D[p+'_W_ih'].reshape(3,64,8); R=D[p+'_W_hh'].reshape(3,64,64)
    bi=D[p+'_b_ih'].reshape(3,64); bh=D[p+'_b_hh'].reshape(3,64)
    core=np.where(np.any(I[0]!=0,axis=1))[0]
    lin=np.setdiff1d(np.arange(64),core)
    r=(1+np.tanh((bi[0,lin]+bh[0,lin])/2))/2
    z=(1+np.tanh((bi[1,lin]+bh[1,lin])/2))/2
    M=np.diag(z)+((1-z)*r)[:,None]*R[2][np.ix_(lin,lin)]
    N=(1-z)[:,None]*I[2,lin,:]
    d=(1-z)*(bi[2,lin]+r*bh[2,lin])
    C=np.concatenate([R[g][np.ix_(core,lin)] for g in range(3)]+[D[p+'_V'][:,lin]],axis=0)
    print(p,'core',core,'linear',lin)
    print('core-to-linear max',np.max(np.abs(R[2][np.ix_(lin,core)])))
    print('r range',r.min(),r.max(),'z range',z.min(),z.max(),'bias norm',np.linalg.norm(d))
    print('M eigenvalues',np.sort_complex(eigvals(M)))
    print('svd(M)',svdvals(M))
    print('svd(N)',svdvals(N),'svd(C)',svdvals(C))
    P=solve_discrete_lyapunov(M,N@N.T+np.outer(d,d))
    Q=solve_discrete_lyapunov(M.T,C.T@C)
    pv,pu=np.linalg.eigh(P)
    L=pu*np.sqrt(np.maximum(pv,0))[None,:]
    hv=np.linalg.eigvalsh(L.T@Q@L)
    print('Hankel singular values',np.sqrt(np.maximum(hv,0))[::-1])
    print('diag P range',np.min(np.diag(P)),np.max(np.diag(P)))
    for k,a in dict(core=core,lin=lin,r=r,z=z,M=M,N=N,d=d,C=C,P=P,Q=Q).items():out[p+'_'+k]=a
np.savez('/work/linear_analysis.npz',**out)
