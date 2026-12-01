# WHY: Compare analytic drift signatures using regressions between weights only, never inputs, labels-as-examples, or network outputs.
import numpy as np
from scipy.special import expit
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']
src=np.array([0,4,5,6,8,11]); dst=np.array([9,3,9,9,3,3])
strength=np.linalg.norm(B-B.mean(0),axis=0)
y=A.mean(1)
f=np.clip((strength-.135)/.095,0,1)
N=np.c_[np.ones(128),strength,strength**2,B.mean(0)]
def fit(q):
    if q.ndim==1: q=q[:,None]
    X=np.c_[N,q]
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    e=y-X@co
    leverage=np.sum(X*np.linalg.pinv(X).T,axis=1)
    loo=np.sqrt(np.mean((e/(1-leverage))**2))
    return loo,np.sqrt(np.mean(e**2)),co
s=B[src].mean(0)-B[[3,9]].mean(0)
print('linear contrast:',fit(s))
models=[]
for up in [.015,.025,.035]:
 for down in [.005,.015,.025]:
  Br=B.copy()
  Br[src]+=up*f
  Br[[3,9]]-=down*f
  BC=Br-Br.mean(0)
  diff=Br[src]-Br[dst]
  for off in [.02,.05,.1,.2,1.]:
   relevance=np.maximum(BC[src]+off,0)
   F=(diff*relevance).mean(0)
   Q=((diff*relevance)**2).mean(0)
   for noise in [.05,.2,.8,3.]:
    q=f*F/np.sqrt(F**2+noise*Q+1e-12)
    loo,rmse,co=fit(q)
    models.append((loo,rmse,up,down,off,noise,co[-1],q.mean(),q.std()))
models.sort()
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print('best normalized signatures: LOO, RMS, source up, target down, relevance offset, noise, slope, signature mean/std')
print(np.array(models[:20]))
# Compare with non-saturated quadratic and linear signatures.
for up,down in [(0,0),(.025,.015)]:
 Br=B.copy(); Br[src]+=up*f; Br[[3,9]]-=down*f
 BC=Br-Br.mean(0)
 diff=Br[src]-Br[dst]
 for off in [.03,.06,.1,.2]:
  q=f*(diff*np.maximum(BC[src]+off,0)).mean(0)
  print('quadratic',up,down,off,fit(q)[:2],fit(q)[2][-1])
np.save('/work/drift_model_stats.npy',np.array(models))
