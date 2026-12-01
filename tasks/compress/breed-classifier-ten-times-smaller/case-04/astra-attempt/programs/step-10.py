# WHY: Inspect classifier weight structure and compare independent versus
# correlation-aware row-norm metrics. No head or network is evaluated on an input.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
# Load definitions and source-only weight metrics, stopping before candidate construction.
text=open('/work/build_task_weighted.py').read()
prefix=text.split("\nOUT={}")[0]
ns={}
exec(compile(prefix,'weight_metric_definitions','exec'),ns)
Z=ns['Z']; GS=ns['GS']; MU=ns['MU']
f=Z['fc1_w']; c=Z['fc2_w']-Z['fc2_w'].mean(0,keepdims=True)
u=np.sqrt(np.maximum(np.diag(GS[6]),1e-10));u/=np.median(u)
vn=f*u
ind=np.linalg.norm(vn,axis=1)
K=ns['feature_metric'](GS[6],u)
cor=np.sqrt(np.maximum(np.einsum('oi,ij,oj->o',f,K,f),1e-10))
direction=(vn.sum(1)+Z['fc1_b']/np.median(MU[5]))
t0=direction/ind;t1=direction/cor
importance=np.linalg.norm(c,axis=0)*np.linalg.norm(f,axis=1)
for name,t in [('independent',t0),('filter-Gram',t1)]:
    d=.5*(1+t/np.sqrt(1+t*t))
    print(name,'gate quantiles',np.round(np.quantile(d,[0,.1,.25,.5,.75,.9,1]),3))
    print('  class-weight energy in gate < .1 / .25',
          [float(np.sum(importance[d<v]**2)/np.sum(importance**2)) for v in [.1,.25]])
print('correlated / independent coefficient-norm ratio quantiles',
      np.round(np.quantile(cor/ind,[0,.1,.25,.5,.75,.9,1]),3))
for low,high in [(-np.inf,-2),(-2,-.5),(-.5,.5),(.5,2),(2,np.inf)]:
    take=(t0>=low)&(t0<high)
    print('sign-balance bin',low,high,'count',take.sum(),
          'mean readout column norm',float(np.mean(np.linalg.norm(c[:,take],axis=0))))
