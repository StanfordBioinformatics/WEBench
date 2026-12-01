# WHY: Compare decompositions by their weight-tensor objective and materialize a valid compressed candidate.
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
import sys, time
sys.path.insert(0,'/work')
from factorize import Factorizer, coefficients
import numpy as np
P=np.load('/work/tensor_geometry.npz')
S=np.load('/work/folded.npz')
fac=Factorizer(np.load('/work/chosen_metric.npy'),P['G'],P['t6'],S['H'])
old=np.load('/work/factor_run0.npz')
best=(float(old['loss']),old['x'].copy(),'cluster0')
runs=[('cluster',j) for j in range(1,7)]+[('signed',0),('mixed8',1),('mixed10',2),('mixed12',3),('svd',0)]
for kind,seed in runs:
    start=time.time()
    res=fac.optimize(fac.initialize(kind,seed),maxiter=600)
    out=fac.calculate(res.x,details=True)
    tag=f'{kind}{seed}'
    np.savez('/work/factor_'+tag+'.npz',x=res.x,**out)
    print(tag,'loss',round(out['loss'],7),'iters',res.nit,
          'threshold range',np.round(np.percentile(out['t'],[0,50,100]),3),
          'seconds',round(time.time()-start,2))
    if out['loss']<best[0]:
        best=(out['loss'],res.x.copy(),tag)
loss,x,tag=best
out=fac.calculate(x,details=True)
np.savez('/work/factor_best.npz',x=x,tag=tag,**out)
V,t,D=out['V'],out['t'],out['D']
# The coefficient map expresses each new direction in the original standardized filter basis.
C=np.linalg.solve(fac.U.T,V.T).T
Anew=C@(S['A']/P['sig6'][:,None])
bnew=C@((S['b']-P['beta6'])/P['sig6'])+t
cc,_=coefficients(t,fac.N)
dnew=S['d']+P['G']@fac.cs[0]-D@cc[0]
answer=dict(conv6_w=Anew.reshape(20,128,7,1),conv6_b=bnew,fc1_w=D,fc1_b=dnew)
np.savez('/work/base_candidate.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})
print('BEST',tag,loss)
print('coefficient-map row norms',np.round(np.linalg.norm(C,axis=1),3))
for name,v in answer.items():
    print(name,v.shape,'max absolute',float(np.max(np.abs(v))))
print('per-degree relative tensor residual:')
R=fac.R; X=fac.U@V.T; Y=V@V.T
for n in range(1,13):
    Gs=P['G']*fac.cs[n][None,:]
    Gc=D*cc[n][None,:]
    ss=np.sum((Gs.T@fac.Q@Gs)*R**n)
    sc=np.sum((Gs.T@fac.Q@Gc)*X**n)
    ccost=np.sum((Gc.T@fac.Q@Gc)*Y**n)
    print(n,'source',round(ss,5),'residual',round(ss-2*sc+ccost,5))
