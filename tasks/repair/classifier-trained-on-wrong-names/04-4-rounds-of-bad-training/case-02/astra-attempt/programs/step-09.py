# WHY: Test sensitivity of the weight-only drift estimate to positive directions derived from conv6 and attention weights.
import numpy as np
from scipy.optimize import minimize_scalar
np.set_printoptions(precision=6,suppress=True,linewidth=180)
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; a=z["fc1_b"]
groups=[[0,1,5,6],[2,8,10,7],[4,9,11,3]]
d=np.mean([B[g[3]]-B[g[:3]].mean(0) for g in groups],axis=0)
dc=d-d.mean()
cn=np.linalg.norm(z["conv6_w"].reshape(128,-1),axis=1)
q=z["attn_q"]
dirs={
    "uniform":np.ones(128),
    "conv6_norm":cn,
    "conv6_norm_squared":cn**2,
    "attention_exp":np.exp((q-q.mean())/0.2),
    "norm_attention":cn*np.exp((q-q.mean())/0.2),
}
for name,v in dirs.items():
    v=v/v.sum()
    r=A@v
    alpha=(r-r.mean())@dc/(dc@dc)
    print(name,"r mean/std",r.mean(),r.std(),"alpha",alpha,
          "correlation",np.corrcoef(r,d)[0,1],
          "residual std",np.std(r-alpha*dc))
print("Attention q quantiles",np.quantile(q,[0,.1,.5,.9,1]))
print("Right-regression vector correlations with trunk weight summaries")
loading=(dc@A)/(dc@dc)
print(np.corrcoef([loading,q,cn,z["conv6_b"]]))
print("fc2 source/receiver quantile contrast pooled by level:")
src=np.array([0,1,2,4,5,8,9,10,11]); dst=np.array([3,6,7])
for p in [.25,.5,.65,.75,.8,.85,.9,.95,.975]:
    qv=np.quantile(B,p,axis=1)
    print(p,qv[dst].mean()-qv[src].mean())
