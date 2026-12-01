# WHY: Nested parameter-only validation of coefficient-specific weight reconstruction.
import numpy as np,itertools,time
from scipy.linalg import eigh
w=np.load("/work/source_weights.npz");geo=np.load("/work/weight_geometry.npz")
B,C=w["W2"],w["W3"]
keep=np.setdiff1d(np.arange(16),w["lost_units"].astype(int))
active=keep[np.linalg.norm(B[keep],axis=1)>1]
dead=np.setdiff1d(keep,active)
fd=np.load("/work/bias_spectral_cv.npz");F=fd["features"]
G=C.T@C;G/=np.mean(np.diag(G)[active])
Cp=np.maximum(C,0);Gp=Cp.T@Cp;Gp/=np.mean(np.diag(Gp)[active])
kernels=[];prior=[];labels=[]
# Decoder geometry models, both with and without inactive-row constraints.
for blend in [0,.25,.75]:
 for lam in [.1,1,10]:
  kernels.append(((1-blend)*G+blend*Gp,lam,True))
  prior.append(1/18);labels.append(("gram",blend,lam))
# Compact bias/statistic coordinate models.
subsets=[(i,) for i in range(14)]+list(itertools.combinations(range(14),2))
subsets += [(1,2,3),(1,2,3,4),(0,1,2),tuple(range(14))]
for cols in subsets:
 X=np.column_stack([np.ones(16),F[:,cols]])
 for lam in [.1,1,10]:
  kernels.append((X@X.T,lam,False))
  prior.append(.5/(3*len(subsets)));labels.append(("stats",cols,lam))
prior=np.array(prior);prior/=prior.sum()
ev,U=eigh(geo["first_angularfull"]);U=U[:,::-1];ev=ev[::-1]
Y=B@U
def models(tr):
 predictions=[];errors=[]
 for S,lam,use_dead in kernels:
  tt=np.r_[tr,dead] if use_dead else tr
  P=S[:,tt]@np.linalg.inv(S[np.ix_(tt,tt)]+lam*np.eye(len(tt)))
  HY=P@Y[tt]
  h=np.diag(P[tt])[:len(tr)]
  loo=(Y[tr]-HY[tr])/(1-h[:,None])
  predictions.append(HY)
  errors.append(np.mean(loo*loo,axis=0))
 # Zero predictor and constant active-row mean as explicit conservative models.
 predictions.extend([np.zeros_like(Y),np.tile(Y[tr].mean(0),(16,1))])
 errors.extend([np.mean(Y[tr]**2,axis=0),
                np.mean(((Y[tr]-Y[tr].mean(0))*len(tr)/(len(tr)-1))**2,axis=0)])
 return np.array(predictions),np.array(errors)
allprior=np.r_[prior*.8,.1,.1]
metrics=[np.eye(320),geo["H"]@geo["H"],geo["first_angularfull"],geo["first_angular_summary"]]
den=[np.einsum("ij,jk,ik->",B[active],M,B[active]) for M in metrics]
taus=[0,.03,.1,.3,1.]
out={t:[] for t in taus}
start=time.time()
for j in active:
 tr=active[active!=j]
 pred,err=models(tr)
 scale=np.maximum(np.mean(Y[tr]**2,axis=0),.001)
 for tau in taus:
  if tau==0:
   p=pred[np.argmin(err,axis=0),j,np.arange(320)]
  else:
   z=np.log(allprior[:,None])-(err-err.min(0))/(tau*scale[None,:])
   z-=z.max(0)
   ww=np.exp(z);ww/=ww.sum(0)
   p=np.sum(ww*pred[:,j,:],axis=0)
  out[tau].append(p@U.T)
for tau in taus:
 P=np.array(out[tau]);E=P-B[active]
 print("tau",tau,"scores",[float(np.einsum("ij,jk,ik->",E,M,E)/d) for M,d in zip(metrics,den)])
print("seconds",time.time()-start)
pred,err=models(active)
np.savez("/work/coefficient_models.npz",predictions=pred,errors=err,prior=allprior,U=U,eigenvalues=ev,
         active=active,labels=np.array([str(l) for l in labels]+["zero","mean"]))
np.savez("/work/coefficient_nested_cv.npz",taus=np.array(taus),predictions=np.array([out[t] for t in taus]))
