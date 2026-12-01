# WHY: Diagnose the compressed parameter tensors and coefficient magnitudes, using weights only.
import numpy as np, sys
sys.path.insert(0,'/work')
from tensor_objective import kernels
from scipy.special import ndtr
Z=np.load('/work/tensor_setup.npz'); A=np.load('/work/source_weights.npz')
N=Z['N']; B=Z['B']; Bm=Z['Bm']; cs=Z['cs']; ct=Z['ct']; L=Z['L']
for name in ['pairs','greedy','clusters']:
    Q=np.load('/work/factor_'+name+'.npz')
    U=Q['U']; D=Q['D']; Dm=L@D
    ss=N@N.T; st=N@U.T; tt=U@U.T
    print('\n',name)
    for j,p in enumerate(Z['degrees']):
        Ts=Bm*cs[j]; Tc=Dm*ct[j]
        total=np.sum((Ts.T@Ts)*ss**p)
        err=total-2*np.sum((Ts.T@Tc)*st**p)+np.sum((Tc.T@Tc)*tt**p)
        if p<=6: print('order',p,'norm squared',total,'residual',err,'relative',err/total)
    d0=B.sum(1)-D.sum(1)
    print('unweighted zeroth tensor norms',np.linalg.norm(B.sum(1)),np.linalg.norm(D.sum(1)),np.linalg.norm(d0))
    print('weighted zeroth tensor residual squared at phi(0) scale',np.linalg.norm(L@d0)**2/(2*np.pi))
    print('direction maximum cosine quantiles',np.quantile(np.max(N@U.T,axis=0),[0,.25,.5,.75,1]))
    newF=U@Z['T']; newb=U@Z['tb']+float(Z['t0'])
    t=Z['t']; m=np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
    newb1=A['fc1_b']+B@m-D.sum(1)*float(Z['m0'])
    print('new conv norms',np.quantile(np.linalg.norm(newF,axis=1),[0,.25,.5,.75,1]))
    print('new fc1 column norms',np.quantile(np.linalg.norm(D,axis=0),[0,.25,.5,.75,1]))
    print('fc1 bias correction norm/max',np.linalg.norm(newb1-A['fc1_b']),np.max(abs(newb1-A['fc1_b'])))
