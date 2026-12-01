# WHY: Check sensitivity of the weight-only fc1 reversal estimate to a common Gram offset.
import numpy as np
from scipy.optimize import least_squares
A=np.array(W["fc1_w"]); C=np.array(W["conv6_w"]).reshape(128,-1)
m=np.load("/work/weight_reversal_model.npz")
G0=m["G0"]; G1=m["G1"]; GC=C@C.T
mask=~np.eye(128,dtype=bool)
print("input Gram means",np.mean((A.T@A)[mask]),np.mean(GC[mask]))
for name,w in [("raw",np.ones(128)),("normalized",1/np.sqrt(np.diag(GC)))]:
 CC=GC*np.outer(w,w); J=np.outer(w,w)
 def fun(p):
  ca,eta,scale,offset=p
  AA=(A-ca*G0-eta*G1)*w
  return ((AA.T@AA)-scale*CC-offset*J)[mask]
 for constrained in [False,True]:
  low=[0,0,0,0 if constrained else -.1]
  high=[3,1,4,.1]
  fit=least_squares(fun,[1,.1,1.2,.001],bounds=(low,high),
                    xtol=1e-11,ftol=1e-11,gtol=1e-11)
  print(name,"nonnegative-offset",constrained,"common/class/scale/offset",np.round(fit.x,6),
        "residual",np.linalg.norm(fit.fun))
# Compare unchanged and proposed edited matrices structurally, never on inputs.
B=np.load("/work/output_reconstruction.npz")["B"]
ca,eta=m["normalized"][:2]
AA=A-ca*G0-eta*G1
print("proposed fc1 edit norm",np.linalg.norm(AA-A))
print("relative per-row fc1 edit quantiles",np.quantile(np.linalg.norm(AA-A,axis=1)/np.linalg.norm(A,axis=1),[0,.25,.5,.75,1]))
print("corrected output-weight/first-layer product norms",np.round(np.linalg.norm(B@AA,axis=1),3))
print("corrected product row means",np.round((B@AA).mean(1),4))
print("fc1 weight ranges",AA.min(),AA.max())
