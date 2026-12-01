# WHY: Compare weight-decomposition initialisations and derive an alternative weight-space metric from layer 5.
import sys, numpy as np
sys.path.insert(0,"/work")
from tensor_compress import run
from scipy.special import ndtr, eval_hermitenorm, factorial
trials=[("linear",1),("linear",2),("linear",3),("paired",0),
        ("mixed",0),("mixed",1),("mixed",2)]
scores=[]
for kind,seed in trials:
    tag=f"tensor_{kind}{seed}"
    d=run(kind,seed,1400,True,tag)
    scores.append((d["loss"],tag))
print("Weight-only ranking",sorted(scores))
w=np.load("/work/source_weights.npz")
z=np.load("/work/folded.npz")
C5=w["conv5_w"].astype(float).reshape(128,-1)
unit5=C5/np.linalg.norm(C5,axis=1)[:,None]
K5=unit5@unit5.T
g5=w["bn5_gamma"].astype(float); be5=w["bn5_beta"].astype(float)
t5=be5/g5; ph5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
cov5=np.zeros((128,128))
for m in range(1,17):
    co=g5*ndtr(t5) if m==1 else g5*ph5*eval_hermitenorm(m-2,-t5)/np.sqrt(factorial(m))
    cov5+=np.outer(co,co)*K5**m
mu5=g5*ph5+be5*ndtr(t5)
second=(g5*g5+be5*be5)*ndtr(t5)+g5*be5*ph5
var5=second-mu5*mu5
cov5+=np.diag(var5-np.diag(cov5))
C6=z["C"].reshape(128,128,7)
K6=np.einsum("nik,ij,mjk->nm",C6,cov5,C6,optimize=True)
predvar=np.diag(K6).copy()
K6/=np.sqrt(predvar[:,None]*predvar[None,:])
unit6=z["C"]/np.linalg.norm(z["C"],axis=1)[:,None]
Kiso=unit6@unit6.T
print("Alternative metric eigenvalue range",np.linalg.eigvalsh(K6)[[0,-1]])
print("Correlation of off-diagonal weight metrics",
      np.corrcoef(K6[np.triu_indices(128,1)],Kiso[np.triu_indices(128,1)])[0,1])
print("Layer-5-derived covariance variance / BN variance quantiles",
      np.quantile(predvar/(z["gamma"]**2),[0,.1,.5,.9,1]))
np.savez("/work/alternative_metric.npz",cov5=cov5,K6=K6,Kiso=Kiso,predvar=predvar)
