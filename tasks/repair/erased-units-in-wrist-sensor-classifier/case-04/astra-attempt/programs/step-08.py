# WHY: Cross-validate nonlinear weight-coordinate completion against intact W2 rows only.
import numpy as np,time
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
w=np.load("/work/source_weights.npz")
B,C=w["W2"],w["W3"]
keep=np.setdiff1d(np.arange(16),w["lost_units"].astype(int))
active=keep[np.linalg.norm(B[keep],axis=1)>1]
records=[]
start=time.time()
for scale in [.6,.8,1.,1.3,1.7]:
 for mode in ["linear","poly2","poly3","rbf1","rbf2","rbf4","rbf8"]:
  for reg in [.01,.1,1.,10.]:
   preds=[];truth=[]
   for j in active:
    tr=keep[keep!=j]
    X=C[:,tr]; Z=B[tr].T/scale
    dim=len(tr)
    if mode=="linear":
     K=X@X.T; Q=Z@X.T
    elif mode.startswith("poly"):
     degree=int(mode[-1])
     normal=.04*dim
     K=(1+(X@X.T)/normal)**degree
     Q=(1+(Z@X.T)/normal)**degree
    else:
     gamma=float(mode[3:])/(.04*dim)
     K=np.exp(-gamma*cdist(X,X,"sqeuclidean"))
     Q=np.exp(-gamma*cdist(Z,X,"sqeuclidean"))
    K.flat[::321]+=reg
    coef=cho_solve(cho_factor(K,check_finite=False),C[:,j],check_finite=False)
    preds.append(scale*(Q@coef));truth.append(B[j])
   p=np.array(preds);t=np.array(truth)
   alpha=np.sum(p*t)/(np.sum(p*p)+1e-20)
   error=np.sum((alpha*p-t)**2)/np.sum(t*t)
   records.append((error,scale,mode,reg,alpha))
records.sort()
print("seconds",time.time()-start)
print("best weight-only cross-validation results (relative MSE, coordinate scale, kernel, ridge, output scale)")
for rec in records[:25]:print(rec)
np.savez("/work/nonlinear_cv.npz",records=np.array(records,dtype=str))
