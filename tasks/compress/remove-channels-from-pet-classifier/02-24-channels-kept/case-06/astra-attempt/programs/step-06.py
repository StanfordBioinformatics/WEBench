# WHY: Decompose the chosen weight-only approximation error and inspect submitted parameter ranges.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys,numpy as np
sys.path.insert(0,'/work')
from weight_compress import TensorCompression,coeff,N
M=TensorCompression()
x=np.load('/work/tensor_cluster_1.npy')
out=M.evaluate(x,details=True)
C=out['C']; B=out['B']; beta=out['beta']
A=M.A; P=M.P
ss=A.T@P@A; cc=B.T@P@B; cs=B.T@P@A
errors=np.zeros(N); totals=np.zeros(N)
for weight,S in zip(M.weights,M.S):
    sig=np.sqrt(np.diag(C@S@C.T))
    u,*_=coeff(beta/sig)
    dc=sig[:,None]*u
    Rss=S/M.gamma[:,None]/M.gamma[None,:]
    Rcc=(C@S@C.T)/sig[:,None]/sig[None,:]
    Rcs=(C@S)/sig[:,None]/M.gamma[None,:]
    for j in range(N):
        Kss=np.outer(M.ds[:,j],M.ds[:,j])*Rss**(j+1)
        Kcc=np.outer(dc[:,j],dc[:,j])*Rcc**(j+1)
        Kcs=np.outer(dc[:,j],M.ds[:,j])*Rcs**(j+1)
        total=np.sum(ss*Kss)
        error=total+np.sum(cc*Kcc)-2*np.sum(cs*Kcs)
        errors[j]+=weight*error
        totals[j]+=weight*total
for j in range(8):
    print('order',j+1,'fraction of total',totals[j]/M.constant,
          'relative approximation error',errors[j]/totals[j],
          'contribution to residual',errors[j]/M.constant)
d=np.load('/work/tensor_cluster_1.npz')
print('fc1 bias correction norm',np.linalg.norm(d['fc1_b']-M.D['fc1_b']))
print('fc1 bias correction percentiles',np.percentile(d['fc1_b']-M.D['fc1_b'],[0,10,50,90,100]))
for k in d.files:
    print(k,d[k].shape,'range',d[k].min(),d[k].max(),'norm',np.linalg.norm(d[k]))
print('C most positive/negative coefficients',C.min(),C.max())
print('source and compressed folded kernel norms',
      np.percentile(np.linalg.norm(M.F,axis=1),[0,50,100]),
      np.percentile(np.linalg.norm(d['conv6_w'].reshape(24,-1),axis=1),[0,50,100]))
