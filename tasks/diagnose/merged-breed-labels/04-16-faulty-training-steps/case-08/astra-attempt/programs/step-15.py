# WHY: Check whether inferred merge directions align coherently across fc1 weight columns, using weights only.
import numpy as np
from scipy.special import expit
z=np.load("/work/weights.npz"); v=z["fc1_w"]; w=z["fc2_w"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
s=expit((w-w.mean(0))/.04)
D=np.column_stack([
    sum(s[c]*(w[j]-w[c]) for c in g if c!=j)/3
    for g,j in zip(groups,[1,4,8])
])
N=np.column_stack([np.ones(128),z["fc1_b"],np.linalg.norm(v,axis=1),np.linalg.norm(w,axis=0)])
X=np.column_stack([N,D])
coef=np.linalg.lstsq(X,v,rcond=None)[0][-3:]
np.set_printoptions(precision=5,suppress=True)
for name,c in zip(["A -> 1","B -> 4","C -> 8"],coef):
    print(name,"column coefficient mean/median",c.mean(),np.median(c),
          "positive fraction",(c>0).mean(),
          "quartiles",np.quantile(c,[.25,.75]))
rng=np.random.default_rng(274)
boot=[]
m=v.mean(1)
for k in range(2000):
    ix=rng.integers(0,128,128)
    boot.append(np.linalg.lstsq(X[ix],m[ix],rcond=None)[0][-3:])
boot=np.array(boot)
print("Neuron-bootstrap coefficient quantiles (5%,50%,95%):")
print(np.quantile(boot,[.05,.5,.95],axis=0))
print("Fraction of bootstrap coefficients > 0:",(boot>0).mean(0))
