# WHY: Evaluate spectral matrix completion exclusively against withheld intact weight rows.
import numpy as np,time
from scipy.linalg import eigh
w=np.load("/work/source_weights.npz"); geo=np.load("/work/weight_geometry.npz")
B,C=w["W2"],w["W3"]
keep=np.setdiff1d(np.arange(16),w["lost_units"].astype(int))
active=keep[np.linalg.norm(B[keep],axis=1)>1]
ev,U=eigh(geo["K"])
ev=np.maximum(ev,1e-10)
BT=B@U
metrics={"raw":np.eye(320),"smooth":geo["H"]@geo["H"],"angle":geo["first_angularfull"]}
den={name:np.einsum("ij,jk,ik->",B[active],M,B[active]) for name,M in metrics.items()}
def scores(pred):
 E=pred-B[active]
 return [float(np.einsum("ij,jk,ik->",E,M,E)/den[name]) for name,M in metrics.items()]
G0=C.T@C
Cp=np.maximum(C,0); Gp=Cp.T@Cp
G0=G0/np.mean(np.diag(G0));Gp=Gp/np.mean(np.diag(Gp))
v=C.T@w["b3"]; Gb=np.outer(v,v)/np.mean(v*v)
one=np.ones((16,16))
records=[];start=time.time()
for blend in [0,.25,.5,.75,1]:
 for bias in [0,.2,1]:
  for const in [0,.3]:
   S=(1-blend)*G0+blend*Gp+bias*Gb+const*one
   for power in [0,.5,1,2]:
    r=(ev/np.median(ev))**power
    for noise in [.001,.01,.1,1,10,100]:
     pred=[]
     for j in active:
      tr=keep[keep!=j]
      lam,V=eigh(S[np.ix_(tr,tr)])
      z=S[j,tr]@V
      pred_modes=np.sum((z[:,None]/(lam[:,None]+noise/r[None,:]))*(V.T@BT[tr]),axis=0)
      pred.append(pred_modes@U.T)
     pred=np.array(pred)
     sc=scores(pred)
     records.append((*sc,blend,bias,const,power,noise))
records=np.array(records)
for m,name in enumerate(metrics):
 order=np.argsort(records[:,m])
 print("best",name)
 print(records[order[:12]])
print("seconds",time.time()-start)
np.savez("/work/spectral_cv.npz",records=records)
